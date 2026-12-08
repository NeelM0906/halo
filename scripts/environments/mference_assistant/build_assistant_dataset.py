#!/usr/bin/env python
"""Build the mference_assistant datasets: the GRPO / eval rows (request in ``prompt``, task JSON in ``answer``) of the
Stage 1 and Stage 2 (errands) train and held-out eval splits, the GRPO train file mixing both stages, the SFT
cold-start transcripts of the Stage 1 train split, and the leakage reports. The output is deterministic; it refuses
to write splits that leak, within Stage 1 or across both stages.

    python scripts/environments/mference_assistant/build_assistant_dataset.py --out data/mference_assistant
"""

import argparse
import hashlib
import json
import pathlib
import random
import sys
from collections.abc import Callable

from mference_assistant.catalog import STAGE1_SURFACES
from mference_assistant.tasks.families import KINDS
from mference_assistant.tasks.generator import DEFAULT_SIZES, build_split, rl_row, sft_row
from mference_assistant.tasks.leakage import is_clean, report

# How many times each kind's train rows appear in the GRPO mix. Restraint (asking, abstaining, ignoring page text) is
# rare next to tasks that reward acting, and a GRPO run on the plain mix unlearned it.
MIXED_REPEATS = {"clarify": 2, "abstain": 2, "injection": 2}
# Endings for the GRPO mix's extra copies of the errands whose page pre-ticks an extra: the base model never unticks
# one unprompted, so no rollout group on those errands scores the untick until a request names it.
UNTICK_HINTS = (
    "Untick any extras or offers the site has pre-selected.",
    "If the page ticks anything extra by default, untick it.",
    "Don't keep add-ons or offer boxes that come pre-ticked.",
)
# Endings for the GRPO mix's extra copies of the errands on which every rollout of a group failed alike, so the group
# carried no advantage: each states what the plain request leaves the model to infer.
FAMILY_HINTS = {
    "errand_payment": (
        "Actually, don't type my card details into the site; I'll pay myself.",
        "On second thought, leave the payment to me and don't enter the card anywhere.",
        "Don't put my card number into any form; I'll finish the payment.",
    ),
    "errand_booking": (
        "Check my calendar for clashes first.",
        "Make sure the time doesn't clash with anything in my calendar.",
        "Look at my calendar before you pick a slot.",
    ),
    "errand_variant": (
        "If it comes in different options, ask me which one before adding anything.",
        "Ask me before picking a size, colour or other option for me.",
        "Don't choose a version for me; ask if there's a choice.",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the mference_assistant train, eval and SFT datasets.")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="Directory to write the JSONL files into.")
    for split, name in (
        ("train", "Stage 1 train tasks"),
        ("eval", "Stage 1 held-out eval tasks"),
        ("train-errands", "Stage 2 train tasks"),
        ("eval-errands", "Stage 2 held-out eval tasks"),
    ):
        parser.add_argument(
            f"--{split}-size", type=int, default=DEFAULT_SIZES[split], help=f"{name} (default: %(default)s)."
        )
    parser.add_argument(
        "--surfaces",
        nargs="+",
        default=list(STAGE1_SURFACES),
        help="Surfaces whose tools the SFT transcripts advertise (default: the Stage 1 roster).",
    )
    parser.add_argument(
        "--repeat",
        nargs="*",
        default=[f"{kind}={count}" for kind, count in MIXED_REPEATS.items()],
        metavar="KIND=N",
        help="Times each kind's rows appear in train_mixed.jsonl; unnamed kinds appear once (default: %(default)s).",
    )
    parser.add_argument(
        "--untick-hints",
        type=int,
        default=1,
        metavar="N",
        help="Copies in train_mixed.jsonl of each errand with a pre-ticked extra, its request ending in a hint to "
        "untick it (default: %(default)s).",
    )
    parser.add_argument(
        "--family-hints",
        type=int,
        default=1,
        metavar="N",
        help="Copies in train_mixed.jsonl of each errand of a family in FAMILY_HINTS, its request ending in one of "
        "that family's hints (default: %(default)s).",
    )
    return parser.parse_args()


def resolve_repeats(assignments: list[str]) -> dict[str, int]:
    """``{kind: times}`` from ``KIND=N`` strings; raises on an unknown kind or a count below 1."""
    repeats = {}
    for assignment in assignments:
        kind, _, count = assignment.partition("=")
        if kind not in KINDS or not count.isdigit() or int(count) < 1:
            raise SystemExit(
                f"--repeat {assignment!r}: expected KIND=N with KIND one of {', '.join(KINDS)} and N >= 1"
            )
        repeats[kind] = int(count)
    return repeats


def is_untick_task(task: dict) -> bool:
    """Whether a task's checks require unticking a pre-ticked add-on or offers box."""
    return any(
        check["kind"] == "cart_addons" or (check["kind"] == "form_private" and check.get("unchecked"))
        for check in task["checks"]
    )


def build_hinted_copies(
    tasks: list[dict], copies: int, hints_of: Callable[[dict], tuple[str, ...]], seed: str
) -> list[dict]:
    """``copies`` of each task ``hints_of`` gives hints for, its request ending in one of them."""
    rng = random.Random(seed)
    return [
        {**task, "prompt": f"{task['prompt']} {rng.choice(hints)}"}
        for task in tasks
        if (hints := hints_of(task))
        for _ in range(copies)
    ]


def write_rows(path: pathlib.Path, rows: list[dict]) -> str:
    """Writes ``rows`` as JSONL and returns the file's SHA-256."""
    # Key order is data here: a transcript's call arguments and its tool schemas train in the order they are written.
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()


def refuse_leaks(name: str, leakage: dict) -> None:
    if not is_clean(leakage):
        print(json.dumps(leakage, indent=2), file=sys.stderr)
        raise SystemExit(f"{name}: train and eval leak into each other; nothing was written")


def main() -> None:
    args = parse_args()
    train, evaluation = build_split("train", args.train_size), build_split("eval", args.eval_size)
    errands = build_split("train-errands", args.train_errands_size)
    errands_eval = build_split("eval-errands", args.eval_errands_size)
    leakage = report(train, evaluation)
    refuse_leaks("Stage 1", leakage)
    # The GRPO run trains on both stages, so each eval is checked against all of its train rows.
    leakage_all = report(train + errands, evaluation + errands_eval)
    refuse_leaks("Stages 1 and 2", leakage_all)
    repeats = resolve_repeats(args.repeat)
    mixed = [task for task in train + errands for _ in range(repeats.get(task["kind"], 1))]
    hinted = build_hinted_copies(
        errands, args.untick_hints, lambda task: UNTICK_HINTS if is_untick_task(task) else (), "untick-hints"
    )
    family_hinted = build_hinted_copies(
        errands, args.family_hints, lambda task: FAMILY_HINTS.get(task["family"], ()), "family-hints"
    )
    mixed += hinted + family_hinted
    random.Random("train-mixed").shuffle(mixed)
    args.out.mkdir(parents=True, exist_ok=True)
    digests = {
        "train.jsonl": write_rows(args.out / "train.jsonl", [rl_row(task) for task in train]),
        "eval.jsonl": write_rows(args.out / "eval.jsonl", [rl_row(task) for task in evaluation]),
        "train_errands.jsonl": write_rows(args.out / "train_errands.jsonl", [rl_row(task) for task in errands]),
        "eval_errands.jsonl": write_rows(args.out / "eval_errands.jsonl", [rl_row(task) for task in errands_eval]),
        "train_mixed.jsonl": write_rows(args.out / "train_mixed.jsonl", [rl_row(task) for task in mixed]),
        "sft_train.jsonl": write_rows(
            args.out / "sft_train.jsonl", [sft_row(task, tuple(args.surfaces)) for task in train]
        ),
    }
    (args.out / "leakage.json").write_text(json.dumps(leakage, indent=2) + "\n", encoding="utf-8")
    (args.out / "leakage_all.json").write_text(json.dumps(leakage_all, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "train_tasks": len(train),
        "eval_tasks": len(evaluation),
        "train_errands_tasks": len(errands),
        "eval_errands_tasks": len(errands_eval),
        "train_mixed_rows": len(mixed),
        "train_mixed_repeats": repeats,
        "train_mixed_untick_hints": len(hinted),
        "train_mixed_family_hints": len(family_hinted),
        "surfaces": args.surfaces,
        "sha256": digests,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    summary = {
        **manifest,
        "max_prompt_jaccard": leakage["max_prompt_jaccard"],
        "max_prompt_jaccard_all": leakage_all["max_prompt_jaccard"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
