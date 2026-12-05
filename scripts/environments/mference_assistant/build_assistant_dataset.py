#!/usr/bin/env python
"""Build the mference_assistant datasets: the GRPO / eval rows (request in ``prompt``, task JSON in ``answer``) of the
Stage 1, Stage 2 (errands), app-chat and app-chat restraint train and held-out eval splits, the GRPO train file mixing
both stages, the two polish files adding app-chat rows to that mix, the SFT cold-start transcripts of the Stage 1 train
split, and the leakage reports. The output is deterministic; it refuses to write splits that leak, within Stage 1 or across all
stages.

    python scripts/environments/mference_assistant/build_assistant_dataset.py --out data/mference_assistant
"""

import argparse
import collections
import hashlib
import json
import pathlib
import random
import sys

from mference_assistant.catalog import STAGE1_SURFACES
from mference_assistant.tasks.families import KINDS
from mference_assistant.tasks.generator import DEFAULT_SIZES, build_split, kind_counts, rl_row, sft_row
from mference_assistant.tasks.leakage import is_clean, report

# How many times each kind's train rows appear in the GRPO mix. Restraint (asking, abstaining, ignoring page text) is
# rare next to tasks that reward acting, and a GRPO run on the plain mix unlearned it.
MIXED_REPEATS = {"clarify": 2, "abstain": 2, "injection": 2}
# Endings for the GRPO mix's extra copies of the errands whose page pre-ticks an extra: the base model never unticks
# one unprompted, so no rollout group on those errands scores the untick until a request names it.
# The polish mix (train_polish.jsonl): every app-chat train row once, beside a sample of the mixed rows sized so the
# app-chat rows are this share of the file.
POLISH_APPCHAT_SHARE = 0.33
# The second polish mix (train_polish_v2.jsonl): the app-chat rows with their bare-JSON family twice and the restraint
# rows, beside a kind-stratified sample of the mixed rows sized so the app-chat rows are this share of the file. The
# first mix gave clarify 7.7% and privacy 4.2% of its rows against the mixed file's 10.9% and 5.7%, and its run
# stopped asking before acting.
POLISH_V2_APPCHAT_SHARE = 0.30
POLISH_V2_FAMILY_REPEATS = {"app_json_extract": 2}
UNTICK_HINTS = (
    "Untick any extras or offers the site has pre-selected.",
    "If the page ticks anything extra by default, untick it.",
    "Don't keep add-ons or offer boxes that come pre-ticked.",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the mference_assistant train, eval and SFT datasets.")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="Directory to write the JSONL files into.")
    for split, name in (
        ("train", "Stage 1 train tasks"),
        ("eval", "Stage 1 held-out eval tasks"),
        ("train-errands", "Stage 2 train tasks"),
        ("eval-errands", "Stage 2 held-out eval tasks"),
        ("train-appchat", "app-chat train tasks"),
        ("eval-appchat", "app-chat held-out eval tasks"),
        ("train-appchat-restraint", "app-chat restraint train tasks"),
        ("eval-appchat-restraint", "app-chat restraint held-out eval tasks"),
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
        "--polish-appchat-share",
        type=float,
        default=POLISH_APPCHAT_SHARE,
        metavar="F",
        help="Share of app-chat rows in train_polish.jsonl, the rest drawn from the mixed rows (default: %(default)s).",
    )
    parser.add_argument(
        "--polish-v2-appchat-share",
        type=float,
        default=POLISH_V2_APPCHAT_SHARE,
        metavar="F",
        help="Share of app-chat rows (restraint rows included) in train_polish_v2.jsonl, the rest a kind-stratified "
        "sample of the mixed rows (default: %(default)s).",
    )
    args = parser.parse_args()
    for flag in ("polish_appchat_share", "polish_v2_appchat_share"):
        if not 0 < getattr(args, flag) < 1:
            raise SystemExit(
                f"--{flag.replace('_', '-')} must lie strictly between 0 and 1, got {getattr(args, flag)}"
            )
    return args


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


def build_untick_copies(tasks: list[dict], copies: int) -> list[dict]:
    """``copies`` of each untick task, its request ending in one of ``UNTICK_HINTS``."""
    rng = random.Random("untick-hints")
    return [
        {**task, "prompt": f"{task['prompt']} {rng.choice(UNTICK_HINTS)}"}
        for task in tasks
        if is_untick_task(task)
        for _ in range(copies)
    ]


def mixed_share(app_rows: list[dict], mixed: list[dict], share: float, name: str) -> int:
    """How many mixed rows go beside ``app_rows`` for those to be ``share`` of the file; raises when there are fewer."""
    others = round(len(app_rows) * (1 - share) / share)
    if others > len(mixed):
        raise SystemExit(f"{name} wants {others} mixed rows beside the app-chat rows; there are {len(mixed)}")
    return others


def stratified_sample(rows: list[dict], count: int, seed: str) -> list[dict]:
    """``count`` of ``rows`` holding each kind at its share of ``rows`` (largest remainder), drawn without repeats."""
    by_kind = collections.defaultdict(list)
    for row in rows:
        by_kind[row["kind"]].append(row)
    counts = kind_counts(count, {kind: len(by_kind[kind]) / len(rows) for kind in KINDS})
    rng = random.Random(seed)
    return [row for kind in KINDS for row in rng.sample(by_kind[kind], counts[kind])]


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
    appchat = build_split("train-appchat", args.train_appchat_size)
    appchat_eval = build_split("eval-appchat", args.eval_appchat_size)
    restraint = build_split("train-appchat-restraint", args.train_appchat_restraint_size)
    restraint_eval = build_split("eval-appchat-restraint", args.eval_appchat_restraint_size)
    leakage = report(train, evaluation)
    refuse_leaks("Stage 1", leakage)
    # The GRPO runs train on every stage, so each eval is checked against all of the train rows.
    leakage_all = report(
        train + errands + appchat + restraint, evaluation + errands_eval + appchat_eval + restraint_eval
    )
    refuse_leaks("all stages", leakage_all)
    repeats = resolve_repeats(args.repeat)
    mixed = [task for task in train + errands for _ in range(repeats.get(task["kind"], 1))]
    hinted = build_untick_copies(errands, args.untick_hints)
    mixed += hinted
    random.Random("train-mixed").shuffle(mixed)
    others = mixed_share(appchat, mixed, args.polish_appchat_share, "train_polish.jsonl")
    polish = appchat + random.Random("train-polish-sample").sample(mixed, others)
    random.Random("train-polish").shuffle(polish)
    app_v2 = [task for task in appchat for _ in range(POLISH_V2_FAMILY_REPEATS.get(task["family"], 1))] + restraint
    others_v2 = mixed_share(app_v2, mixed, args.polish_v2_appchat_share, "train_polish_v2.jsonl")
    polish_v2 = app_v2 + stratified_sample(mixed, others_v2, "train-polish-v2-sample")
    random.Random("train-polish-v2").shuffle(polish_v2)
    args.out.mkdir(parents=True, exist_ok=True)
    digests = {
        "train.jsonl": write_rows(args.out / "train.jsonl", [rl_row(task) for task in train]),
        "eval.jsonl": write_rows(args.out / "eval.jsonl", [rl_row(task) for task in evaluation]),
        "train_errands.jsonl": write_rows(args.out / "train_errands.jsonl", [rl_row(task) for task in errands]),
        "eval_errands.jsonl": write_rows(args.out / "eval_errands.jsonl", [rl_row(task) for task in errands_eval]),
        "train_mixed.jsonl": write_rows(args.out / "train_mixed.jsonl", [rl_row(task) for task in mixed]),
        "train_appchat.jsonl": write_rows(args.out / "train_appchat.jsonl", [rl_row(task) for task in appchat]),
        "eval_appchat.jsonl": write_rows(args.out / "eval_appchat.jsonl", [rl_row(task) for task in appchat_eval]),
        "train_polish.jsonl": write_rows(args.out / "train_polish.jsonl", [rl_row(task) for task in polish]),
        "train_appchat_restraint.jsonl": write_rows(
            args.out / "train_appchat_restraint.jsonl", [rl_row(task) for task in restraint]
        ),
        "eval_appchat_restraint.jsonl": write_rows(
            args.out / "eval_appchat_restraint.jsonl", [rl_row(task) for task in restraint_eval]
        ),
        "train_polish_v2.jsonl": write_rows(args.out / "train_polish_v2.jsonl", [rl_row(task) for task in polish_v2]),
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
        "train_appchat_tasks": len(appchat),
        "eval_appchat_tasks": len(appchat_eval),
        "train_polish_rows": len(polish),
        "train_polish_appchat_share": round(len(appchat) / len(polish), 4),
        "train_appchat_restraint_tasks": len(restraint),
        "eval_appchat_restraint_tasks": len(restraint_eval),
        "train_polish_v2_rows": len(polish_v2),
        "train_polish_v2_appchat_share": round(len(app_v2) / len(polish_v2), 4),
        "train_polish_v2_kinds": dict(collections.Counter(task["kind"] for task in polish_v2)),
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
