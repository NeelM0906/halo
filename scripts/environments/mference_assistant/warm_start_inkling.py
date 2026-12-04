#!/usr/bin/env python
"""Start an Inkling-2-Mini offline GRPO round from an earlier round's adapter. Writes ``<output_dir>/checkpoint-0``
(the source checkpoint's adapter and a step-0 trainer state) unless the run already holds a checkpoint, and prints
the round's ``max_steps``; ``offline.py --resume_from_checkpoint=true --max_steps=<printed>`` then restores the adapter
with a fresh optimizer, schedule and data order, since checkpoint-0 carries no optimizer, scheduler or RNG state.

    python scripts/environments/mference_assistant/warm_start_inkling.py <round>/grpo/checkpoint-<step> \\
        <next round>/grpo --rows <rows.jsonl> --recipe mference_assistant/recipes/offline-grpo-inkling2-mini.yaml
"""

import argparse
import json
import math
import pathlib
import shutil

import yaml

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
TRAINER_STATE = "trainer_state.json"


def resolve_max_steps(rows: pathlib.Path, recipe: dict) -> int:
    """The optimizer steps of one epoch over ``rows``: every turn of a group whose rewards differ, as
    ``drop_degenerate_groups`` keeps them, in batches of ``per_device_train_batch_size * gradient_accumulation_steps``
    (one GPU), the last one short."""
    if not recipe.get("drop_degenerate_groups"):
        raise ValueError("the step count assumes drop_degenerate_groups: true, as the Inkling recipe sets it")
    turns = 0
    # Newlines only: str.splitlines also breaks at U+2028 and U+2029, which model text carries raw inside a string.
    for line in filter(str.strip, rows.read_text(encoding="utf-8").split("\n")):
        row = json.loads(line)
        if max(row["rewards"]) > min(row["rewards"]):
            turns += len(row["completions"])
    if not turns:
        raise ValueError(f"{rows} holds no group whose rewards differ")
    batch = recipe.get("per_device_train_batch_size", 8) * recipe.get("gradient_accumulation_steps", 1)
    return math.ceil(turns / batch)


def build_step_zero_state(source_state: dict, max_steps: int) -> dict:
    """``source_state`` (a trainer state the same recipe saved) rewound to step 0 of a ``max_steps`` run."""
    control = {key: False for key in source_state["stateful_callbacks"]["TrainerControl"]["args"]}
    return source_state | {
        "global_step": 0,
        "epoch": 0.0,
        "max_steps": max_steps,
        "num_train_epochs": 1,
        "log_history": [],
        "best_metric": None,
        "best_global_step": None,
        "best_model_checkpoint": None,
        "total_flos": 0.0,
        "num_input_tokens_seen": 0,
        "stateful_callbacks": {"TrainerControl": {"args": control, "attributes": {}}},
    }


def seed_checkpoint(source: pathlib.Path, output_dir: pathlib.Path, max_steps: int) -> pathlib.Path | None:
    """Writes ``output_dir/checkpoint-0`` and returns it, or ``None`` when ``output_dir`` already holds a checkpoint
    (a resumed round). Raises when ``source`` lacks an adapter file or its trainer state."""
    if any(output_dir.glob(f"checkpoint-*/{TRAINER_STATE}")):
        return None
    missing = [name for name in (*ADAPTER_FILES, TRAINER_STATE) if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{source} has no {', '.join(missing)}: name a Halo LoRA checkpoint directory")
    target = output_dir / "checkpoint-0"
    target.mkdir(parents=True)
    for name in ADAPTER_FILES:
        shutil.copy(source / name, target / name)
    state = build_step_zero_state(json.loads((source / TRAINER_STATE).read_text(encoding="utf-8")), max_steps)
    # Written last: a directory without it is an incomplete checkpoint, which resume passes over.
    (target / TRAINER_STATE).write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed an offline GRPO round of Inkling-2-Mini with an adapter.")
    parser.add_argument("source", type=pathlib.Path, help="The earlier round's checkpoint-<step> directory.")
    parser.add_argument("output_dir", type=pathlib.Path, help="The new round's --output_dir.")
    parser.add_argument("--rows", type=pathlib.Path, required=True, help="The new round's rows.jsonl.")
    parser.add_argument("--recipe", type=pathlib.Path, required=True, help="The recipe the new round trains with.")
    args = parser.parse_args()
    max_steps = resolve_max_steps(args.rows, yaml.safe_load(args.recipe.read_text(encoding="utf-8")))
    seed_checkpoint(args.source, args.output_dir, max_steps)
    print(max_steps)


if __name__ == "__main__":
    main()
