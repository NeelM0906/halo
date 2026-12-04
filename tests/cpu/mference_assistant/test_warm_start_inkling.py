#!/usr/bin/env python
"""Seeding an Inkling-2-Mini offline GRPO round with an earlier round's adapter: checkpoint-0 holds the adapter and a
step-0 trainer state with the round's step count, which counts every turn of a group that carries signal; a round
already holding a checkpoint is left alone."""

import json

import pytest
import yaml

from scripts.environments.mference_assistant import warm_start_inkling as warm
from tests.common.repo import REPO_ROOT

RECIPE = yaml.safe_load((REPO_ROOT / "mference_assistant/recipes/offline-grpo-inkling2-mini.yaml").read_text())
SOURCE_STATE = {
    "best_global_step": None,
    "best_metric": None,
    "best_model_checkpoint": None,
    "epoch": 1.0,
    "eval_steps": 500,
    "global_step": 303,
    "is_hyper_param_search": False,
    "is_local_process_zero": True,
    "is_world_process_zero": True,
    "log_history": [{"loss": 0.1, "step": 1}],
    "logging_steps": 1,
    "max_steps": 303,
    "num_input_tokens_seen": 0,
    "num_train_epochs": 1,
    "save_steps": 25,
    "stateful_callbacks": {
        "TrainerControl": {
            "args": {"should_epoch_stop": False, "should_save": True, "should_training_stop": True},
            "attributes": {},
        }
    },
    "total_flos": 12.0,
    "train_batch_size": 1,
    "trial_name": None,
    "trial_params": None,
}


def _rows(path, groups):
    path.write_text("".join(json.dumps({"completions": [[{}]] * len(r), "rewards": r}) + "\n" for r in groups))
    return path


def _source(tmp_path):
    source = tmp_path / "r1" / "checkpoint-303"
    source.mkdir(parents=True)
    (source / "adapter_config.json").write_text('{"r": 16}')
    (source / "adapter_model.safetensors").write_bytes(b"weights")
    (source / "optimizer.pt").write_bytes(b"moments")
    (source / "trainer_state.json").write_text(json.dumps(SOURCE_STATE))
    return source


def test_the_step_count_covers_every_turn_of_a_group_with_signal(tmp_path):
    assert RECIPE["per_device_train_batch_size"] * RECIPE["gradient_accumulation_steps"] == 16
    # 4 + 3 + 2 turns carry signal (the tied group is dropped): ceil(9 / 16) = 1; 17 of them take 2 steps.
    rows = _rows(tmp_path / "rows.jsonl", [[1, 0, 0, 1], [0.5, 0.5, 0.5, 0.5], [1, 1, 0], [0, 1]])
    assert warm.resolve_max_steps(rows, RECIPE) == 1
    rows = _rows(tmp_path / "rows.jsonl", [[1, 0, 0, 1]] * 4 + [[0, 1]])
    assert warm.resolve_max_steps(rows, RECIPE) == 2
    with pytest.raises(ValueError, match="drop_degenerate_groups"):
        warm.resolve_max_steps(rows, RECIPE | {"drop_degenerate_groups": False})
    with pytest.raises(ValueError, match="no group"):
        warm.resolve_max_steps(_rows(tmp_path / "tied.jsonl", [[1, 1]]), RECIPE)


def test_a_reply_holding_a_unicode_line_separator_stays_one_row(tmp_path):
    """Rows are written with ensure_ascii=False, so a model's U+2028 or U+2029 reaches the file raw inside a string."""
    reply = [{"role": "assistant", "content": "line one\u2028line two\u2029end"}]
    row = {"completions": [reply, reply], "rewards": [1.0, 0.0]}
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    assert "\u2028" in rows.read_text(encoding="utf-8")
    assert warm.resolve_max_steps(rows, RECIPE) == 1


def test_checkpoint_zero_holds_the_adapter_and_a_rewound_state(tmp_path):
    source, run = _source(tmp_path), tmp_path / "r2" / "grpo"
    target = warm.seed_checkpoint(source, run, max_steps=290)
    assert target == run / "checkpoint-0"
    assert sorted(path.name for path in target.iterdir()) == [*warm.ADAPTER_FILES, "trainer_state.json"]
    assert (target / "adapter_model.safetensors").read_bytes() == b"weights"
    state = json.loads((target / "trainer_state.json").read_text())
    assert state["global_step"] == 0 and state["epoch"] == 0.0 and state["max_steps"] == 290
    assert state["log_history"] == [] and state["total_flos"] == 0.0
    assert not any(state["stateful_callbacks"]["TrainerControl"]["args"].values())
    assert state.keys() == SOURCE_STATE.keys() and state["save_steps"] == 25
    # A resumed round keeps its own checkpoints.
    (run / "checkpoint-25").mkdir()
    (run / "checkpoint-25" / "trainer_state.json").write_text("{}")
    (target / "trainer_state.json").unlink()
    assert warm.seed_checkpoint(source, run, max_steps=290) is None


def test_a_source_without_an_adapter_is_refused(tmp_path):
    source = _source(tmp_path)
    (source / "adapter_model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="adapter_model.safetensors"):
        warm.seed_checkpoint(source, tmp_path / "r2", max_steps=1)
    assert not (tmp_path / "r2").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
