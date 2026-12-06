#!/usr/bin/env python
"""Checks, before a run trains, the bucket its checkpoints will be copied to: the token in HF_TOKEN can write there,
and the account's private storage has room for every checkpoint the run saves (a LoRA run's sized by its adapters). The Hub refuses an upload that would
carry an account past its private cap only once that upload arrives, after the run has spent its compute, and a small
write still succeeds on an account a checkpoint would carry past it.

    HF_TOKEN=... python scripts/environments/mference_assistant/publish_preflight.py \
        --dest hf://buckets/<namespace>/<bucket>/<run> --model <start checkpoint dir> --recipe <recipe> --limit-gb 1000
"""

import argparse
import json
import math
import pathlib
import struct
import uuid

import yaml
from huggingface_hub import HfApi

GB = 1e9
# PEFT saves adapters in their parameter dtype; fp32 is the widest, so the estimate holds for any of them.
ADAPTER_BYTES_PER_PARAM = 4


def parse_bucket_uri(uri: str) -> tuple[str, str]:
    """``hf://buckets/<namespace>/<bucket>[/<path>]`` as the bucket id and the path inside it."""
    parts = uri.removeprefix("hf://buckets/").strip("/").split("/", 2)
    if not uri.startswith("hf://buckets/") or len(parts) < 2 or not all(parts[:2]):
        raise ValueError(f"{uri} is not an hf://buckets/<namespace>/<bucket>[/<path>] URI")
    return "/".join(parts[:2]), parts[2] if len(parts) == 3 else ""


def resolve_config(recipe: dict, trainer_args: list[str]) -> dict:
    """The recipe with ``trainer_args`` (``KEY=VALUE``, as the launcher passes them) over it."""
    return recipe | {key: yaml.safe_load(value) for key, value in (arg.split("=", 1) for arg in trainer_args)}


def resolve_checkpoint_count(config: dict) -> int:
    """How many checkpoints a run saves: one each ``save_steps`` and one at the last step. Raises when the run saves
    none or its length is not set in steps."""
    if config.get("save_strategy") != "steps":
        raise ValueError(f"save_strategy is {config.get('save_strategy')!r}: only a steps strategy has a known count")
    max_steps, save_steps = config.get("max_steps"), config.get("save_steps")
    if not isinstance(max_steps, int) or max_steps <= 0 or not isinstance(save_steps, int) or save_steps <= 0:
        raise ValueError(f"max_steps {max_steps!r} and save_steps {save_steps!r} must both be positive step counts")
    return math.ceil(max_steps / save_steps)


def resolve_checkpoint_bytes(model: pathlib.Path, excludes: list[str]) -> int:
    """The bytes one checkpoint copies: the start model's files but those ``excludes`` matches, as a model-only save
    writes the same weights."""
    if not model.is_dir():
        raise ValueError(f"{model} is not a local checkpoint directory: pull the start model before the preflight")
    files = [f for f in model.rglob("*") if f.is_file() and not any(f.match(pattern) for pattern in excludes)]
    return sum(f.stat().st_size for f in files)


def _tensor_shapes(model: pathlib.Path):
    """(name, shape) of every tensor in the model's safetensors files, read from their headers alone."""
    for shard in sorted(model.glob("*.safetensors")):
        with shard.open("rb") as handle:
            header = json.loads(handle.read(struct.unpack("<Q", handle.read(8))[0]))
        yield from ((name, entry["shape"]) for name, entry in header.items() if name != "__metadata__")


def resolve_adapter_bytes(model: pathlib.Path, rank: int, targets: list[str]) -> int:
    """The bytes one LoRA checkpoint holds at most: ``rank`` x (in + out) parameters for every 2-D weight of a module
    named in ``targets``, at fp32. Raises when no weight of the start model matches, which no save could then hold."""
    shapes = [
        shape
        for name, shape in _tensor_shapes(model)
        if name.endswith(".weight") and name.split(".")[-2] in targets and len(shape) == 2
    ]
    if not shapes:
        raise ValueError(f"no 2-D weight of {model} sits in a module named in {targets}: no adapter to size")
    return sum(rank * (rows + cols) for rows, cols in shapes) * ADAPTER_BYTES_PER_PARAM


def resolve_private_bytes(api: HfApi, namespace: str) -> int:
    """The private storage ``namespace`` uses: its private buckets and its private model, dataset and Space repos."""
    used = sum(bucket.size for bucket in api.list_buckets(namespace) if bucket.private)
    for kind, listing in (("model", api.list_models), ("dataset", api.list_datasets), ("space", api.list_spaces)):
        for repo in listing(author=namespace):
            info = api.repo_info(repo.id, repo_type=kind, expand=["usedStorage", "private"])
            used += (info.used_storage or 0) if info.private else 0
    return used


def verify_room(namespace: str, used: int, count: int, each: int, limit_gb: float) -> str:
    """Raises when ``count`` checkpoints of ``each`` bytes carry ``used`` past ``limit_gb``; else the account."""
    after = used + count * each
    account = (
        f"{namespace}: {used / GB:.1f} GB private + {count} checkpoints x {each / GB:.1f} GB = {after / GB:.1f} GB "
        f"of {limit_gb:g} GB"
    )
    if after > limit_gb * GB:
        raise SystemExit(f"{account}: the copy would be refused; free private storage or publish to another bucket")
    return account


def verify_write(api: HfApi, bucket_id: str, prefix: str) -> None:
    """Writes a probe file under ``prefix`` and removes it: raises when the token cannot write to the bucket."""
    probe = f"{prefix}/.preflight-{uuid.uuid4().hex}".lstrip("/")
    api.batch_bucket_files(bucket_id, add=[(b"preflight", probe)])
    api.batch_bucket_files(bucket_id, delete=[probe])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dest", required=True, help="hf://buckets/<namespace>/<bucket>[/<path>] the run copies to.")
    parser.add_argument("--model", type=pathlib.Path, required=True, help="The start checkpoint's local directory.")
    parser.add_argument("--recipe", type=pathlib.Path, required=True, help="The recipe the run trains.")
    parser.add_argument("--trainer-arg", action="append", default=[], metavar="KEY=VALUE", help="Recipe override.")
    parser.add_argument("--exclude", action="append", default=[], metavar="PATTERN", help="A file the copy skips.")
    parser.add_argument("--limit-gb", type=float, required=True, help="The namespace's private storage cap, in GB.")
    args = parser.parse_args()
    bucket_id, prefix = parse_bucket_uri(args.dest)
    namespace = bucket_id.split("/")[0]
    config = resolve_config(yaml.safe_load(args.recipe.read_text()), args.trainer_arg)
    count = resolve_checkpoint_count(config)
    each = (
        resolve_adapter_bytes(args.model, config["lora_r"], config["lora_target_modules"])
        if config.get("use_peft")
        else resolve_checkpoint_bytes(args.model, args.exclude)
    )
    api = HfApi()
    account = verify_room(namespace, resolve_private_bytes(api, namespace), count, each, args.limit_gb)
    verify_write(api, bucket_id, prefix)
    print(f"{account}; {bucket_id} takes writes")


if __name__ == "__main__":
    main()
