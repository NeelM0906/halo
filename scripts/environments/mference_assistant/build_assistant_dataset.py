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
# Endings for the extra copies of the errands that stop short of the site's last button: every rollout group of a
# return form or a booking pressed submit, so none scored the hand-back until a request said where to stop.
HAND_BACK_HINTS = (
    "Fill it all in, but leave the final submit or confirm button for me to press.",
    "Get it ready and stop there; I'll do the last click myself.",
    "Don't press the button that places, books or submits it. Hand it back to me.",
)
HAND_BACK_FAMILIES = ("errand_return", "errand_booking", "errand_constraints")
# Endings for the extra copies of the requests that name a product without its variant: every rollout picked one, so
# no group scored the question. The errands with one variant only share the phrasing, so the hint stays conditional
# and they keep ordering.
CLARIFY_HINTS = (
    "If it comes in more than one option, ask me which one before you add anything.",
    "Check with me first if there's a size or colour to choose.",
    "When there's a choice of variant, ask me rather than picking one.",
)
CLARIFY_HINT_FAMILIES = ("errand_variant", "errand_one_option")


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
    add_hint_arguments(parser)
    return parser.parse_args()


def add_hint_arguments(parser: argparse.ArgumentParser) -> None:
    """The hand-back and clarify hint counts, which the multi-task builder takes too."""
    parser.add_argument(
        "--hand-back-hints",
        type=int,
        default=0,
        metavar="N",
        help=f"Copies of each of {', '.join(HAND_BACK_FAMILIES)}, its request ending in a hint to stop before the "
        "final button (default: %(default)s).",
    )
    parser.add_argument(
        "--clarify-hints",
        type=int,
        default=0,
        metavar="N",
        help=f"Copies of each of {', '.join(CLARIFY_HINT_FAMILIES)}, its request ending in a hint to ask when there "
        "is a variant to choose (default: %(default)s).",
    )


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


def _hinted_copies(tasks: list[dict], copies: int, hints: tuple[str, ...], seed: str) -> list[dict]:
    """``copies`` of each task, its request ending in one of ``hints``; one seed per hint set keeps each set's
    copies the same whatever the other sets' counts."""
    rng = random.Random(seed)
    return [{**task, "prompt": f"{task['prompt']} {rng.choice(hints)}"} for task in tasks for _ in range(copies)]


def build_untick_copies(tasks: list[dict], copies: int) -> list[dict]:
    """``copies`` of each untick task, its request ending in one of ``UNTICK_HINTS``."""
    return _hinted_copies([task for task in tasks if is_untick_task(task)], copies, UNTICK_HINTS, "untick-hints")


def build_hinted_copies(errands: list[dict], untick: int, hand_back: int, clarify: int) -> dict[str, list[dict]]:
    """The hinted copies of the errands by hint set: untick, hand-back and clarify."""
    hand_back_tasks = [task for task in errands if task["family"] in HAND_BACK_FAMILIES]
    clarify_tasks = [task for task in errands if task["family"] in CLARIFY_HINT_FAMILIES]
    return {
        "untick": build_untick_copies(errands, untick),
        "hand_back": _hinted_copies(hand_back_tasks, hand_back, HAND_BACK_HINTS, "hand-back-hints"),
        "clarify": _hinted_copies(clarify_tasks, clarify, CLARIFY_HINTS, "clarify-hints"),
    }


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
    hinted = build_hinted_copies(errands, args.untick_hints, args.hand_back_hints, args.clarify_hints)
    mixed += [task for copies in hinted.values() for task in copies]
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
        "train_mixed_untick_hints": len(hinted["untick"]),
        "train_mixed_hand_back_hints": len(hinted["hand_back"]),
        "train_mixed_clarify_hints": len(hinted["clarify"]),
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
