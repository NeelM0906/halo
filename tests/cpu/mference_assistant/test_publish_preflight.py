#!/usr/bin/env python
"""The publish preflight: it counts every checkpoint a run saves, sizes one by the start model's copied files, counts
only an account's private storage, refuses a run whose checkpoints would carry the account past its cap, and leaves
no probe behind on the bucket."""

import json
import struct
from types import SimpleNamespace

import pytest

from scripts.environments.mference_assistant import publish_preflight as preflight


@pytest.mark.parametrize(
    ("uri", "parsed"),
    [
        ("hf://buckets/LordNeel/halo-runs/phase-2/grpo", ("LordNeel/halo-runs", "phase-2/grpo")),
        ("hf://buckets/LordNeel/halo-runs", ("LordNeel/halo-runs", "")),
    ],
)
def test_a_bucket_uri_splits_into_its_bucket_and_path(uri, parsed):
    assert preflight.parse_bucket_uri(uri) == parsed


@pytest.mark.parametrize("uri", ["/outputs/phase-2", "hf://buckets/LordNeel", "hf://LordNeel/halo-runs/x"])
def test_anything_but_a_bucket_uri_is_refused(uri):
    with pytest.raises(ValueError):
        preflight.parse_bucket_uri(uri)


@pytest.mark.parametrize(
    ("max_steps", "save_steps", "trainer_args", "count"),
    [(50, 25, [], 2), (25, 15, [], 2), (50, 25, ["max_steps=5"], 1), (50, 25, ["save_steps=10"], 5)],
)
def test_a_run_saves_each_save_steps_and_at_its_last_step(max_steps, save_steps, trainer_args, count):
    recipe = {"save_strategy": "steps", "max_steps": max_steps, "save_steps": save_steps}
    assert preflight.resolve_checkpoint_count(preflight.resolve_config(recipe, trainer_args)) == count


@pytest.mark.parametrize(
    "recipe",
    [
        {"save_strategy": "no", "max_steps": 50, "save_steps": 25},
        {"save_strategy": "epoch", "max_steps": 50, "save_steps": 25},
        {"save_strategy": "steps", "max_steps": -1, "save_steps": 25},
        {"save_strategy": "steps", "save_steps": 25},
    ],
)
def test_a_run_with_no_countable_checkpoints_is_refused(recipe):
    with pytest.raises(ValueError):
        preflight.resolve_checkpoint_count(preflight.resolve_config(recipe, []))


def _write_safetensors(path, shapes):
    header = json.dumps({name: {"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]} for name, shape in shapes})
    path.write_bytes(struct.pack("<Q", len(header)) + header.encode())


def test_a_lora_checkpoint_is_sized_by_the_adapters_on_its_target_weights(tmp_path):
    _write_safetensors(
        tmp_path / "model-00001-of-00002.safetensors",
        [
            ("model.layers.0.self_attn.q_proj.weight", [4096, 2048]),
            ("model.layers.0.mlp.up_proj.weight", [8192, 2048]),
        ],
    )
    _write_safetensors(
        tmp_path / "model-00002-of-00002.safetensors",
        [("model.layers.1.self_attn.o_proj.weight", [2048, 4096]), ("model.layers.1.self_attn.q_norm.weight", [256])],
    )
    expected = 64 * ((4096 + 2048) + (2048 + 4096)) * preflight.ADAPTER_BYTES_PER_PARAM
    assert preflight.resolve_adapter_bytes(tmp_path, 64, ["q_proj", "k_proj", "o_proj"]) == expected


def test_a_lora_run_whose_targets_match_no_weight_is_refused(tmp_path):
    _write_safetensors(tmp_path / "model.safetensors", [("model.layers.0.mlp.up_proj.weight", [8192, 2048])])
    with pytest.raises(ValueError):
        preflight.resolve_adapter_bytes(tmp_path, 64, ["q_proj"])


def test_a_checkpoint_is_sized_by_the_files_the_copy_keeps(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"x" * 100)
    (tmp_path / "config.json").write_bytes(b"x" * 10)
    (tmp_path / "optimizer.pt").write_bytes(b"x" * 1000)
    (tmp_path / ".tmp-shard").write_bytes(b"x" * 1000)
    assert preflight.resolve_checkpoint_bytes(tmp_path, ["*.pt", ".tmp*"]) == 110
    with pytest.raises(ValueError):
        preflight.resolve_checkpoint_bytes(tmp_path / "missing", [])


class _Hub:
    """The Hub calls the preflight makes, over one account's buckets and repos."""

    def __init__(self) -> None:
        self.batches: list[dict] = []
        self.repos = {
            "model": [("me/private-model", True, 300), ("me/public-model", False, 10_000)],
            "dataset": [("me/private-data", True, 20)],
            "space": [("me/space", True, None)],
        }

    def list_buckets(self, namespace):
        return [SimpleNamespace(private=True, size=1000), SimpleNamespace(private=False, size=50_000)]

    def _listing(self, kind):
        return lambda author: [SimpleNamespace(id=repo_id) for repo_id, _, _ in self.repos[kind]]

    def __getattr__(self, name):
        kinds = {"list_models": "model", "list_datasets": "dataset", "list_spaces": "space"}
        if name in kinds:
            return self._listing(kinds[name])
        raise AttributeError(name)

    def repo_info(self, repo_id, repo_type, expand):
        (private, used) = next((p, u) for r, p, u in self.repos[repo_type] if r == repo_id)
        return SimpleNamespace(private=private, used_storage=used)

    def batch_bucket_files(self, bucket_id, add=None, delete=None):
        self.batches.append({"bucket": bucket_id, "add": add, "delete": delete})


def test_only_private_buckets_and_repos_count_against_the_cap():
    assert preflight.resolve_private_bytes(_Hub(), "me") == 1000 + 300 + 20


@pytest.mark.parametrize(("used_gb", "room"), [(918, True), (990, False)])
def test_a_run_whose_checkpoints_would_pass_the_cap_is_refused(used_gb, room):
    def verify():
        return preflight.verify_room("me", int(used_gb * preflight.GB), 2, int(16.4 * preflight.GB), 1000)

    if room:
        assert "950.8 GB of 1000 GB" in verify()
    else:
        with pytest.raises(SystemExit):
            verify()


def test_the_write_probe_lands_under_the_run_folder_and_is_removed():
    hub = _Hub()
    preflight.verify_write(hub, "me/halo-runs", "phase-2/grpo")
    (added,), removed = hub.batches[0]["add"], hub.batches[1]["delete"]
    assert added[1].startswith("phase-2/grpo/.preflight-") and removed == [added[1]]
    assert all(batch["bucket"] == "me/halo-runs" for batch in hub.batches)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
