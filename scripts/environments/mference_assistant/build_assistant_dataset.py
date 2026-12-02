#!/usr/bin/env python
"""Build the mference_assistant datasets: the GRPO / eval rows (request in ``prompt``, task JSON in ``answer``) for the
train and held-out eval splits, the SFT cold-start transcripts of the train split, and the leakage report. The output
is deterministic; it refuses to write splits that leak.

    python scripts/environments/mference_assistant/build_assistant_dataset.py --out data/mference_assistant
"""

import argparse
import hashlib
import json
import pathlib
import sys

from mference_assistant.catalog import STAGE1_SURFACES
from mference_assistant.tasks.generator import DEFAULT_SIZES, build_split, rl_row, sft_row
from mference_assistant.tasks.leakage import is_clean, report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the mference_assistant train, eval and SFT datasets.")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="Directory to write the JSONL files into.")
    parser.add_argument(
        "--train-size", type=int, default=DEFAULT_SIZES["train"], help="Train tasks (default: %(default)s)."
    )
    parser.add_argument(
        "--eval-size", type=int, default=DEFAULT_SIZES["eval"], help="Held-out eval tasks (default: %(default)s)."
    )
    parser.add_argument(
        "--surfaces",
        nargs="+",
        default=list(STAGE1_SURFACES),
        help="Surfaces whose tools the SFT transcripts advertise (default: the Stage 1 roster).",
    )
    return parser.parse_args()


def write_rows(path: pathlib.Path, rows: list[dict]) -> str:
    """Writes ``rows`` as JSONL and returns the file's SHA-256."""
    # Key order is data here: a transcript's call arguments and its tool schemas train in the order they are written.
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()


def main() -> None:
    args = parse_args()
    train = build_split("train", args.train_size)
    evaluation = build_split("eval", args.eval_size)
    leakage = report(train, evaluation)
    if not is_clean(leakage):
        print(json.dumps(leakage, indent=2), file=sys.stderr)
        raise SystemExit("the train and eval splits leak into each other; nothing was written")
    args.out.mkdir(parents=True, exist_ok=True)
    digests = {
        "train.jsonl": write_rows(args.out / "train.jsonl", [rl_row(task) for task in train]),
        "eval.jsonl": write_rows(args.out / "eval.jsonl", [rl_row(task) for task in evaluation]),
        "sft_train.jsonl": write_rows(
            args.out / "sft_train.jsonl", [sft_row(task, tuple(args.surfaces)) for task in train]
        ),
    }
    (args.out / "leakage.json").write_text(json.dumps(leakage, indent=2) + "\n", encoding="utf-8")
    manifest = {"train_tasks": len(train), "eval_tasks": len(evaluation), "surfaces": args.surfaces, "sha256": digests}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**manifest, "max_prompt_jaccard": leakage["max_prompt_jaccard"]}, indent=2))


if __name__ == "__main__":
    main()
