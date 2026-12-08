#!/usr/bin/env python
"""Build the multi-task GRPO file: the mference_assistant train rows of both stages (the families the Qwen3.6 baseline
failed most repeated) with instruction-following rows (allenai/IF_multi_constraints_upto5, those overlapping
google/IFEval dropped), function-calling rows (Nemotron pivot) and math rows (DAPO-Math-17k, those overlapping the
GSM8K test split dropped), mixed by source weight. Datasets are read at pinned revisions, so the output is
deterministic; it refuses assistant splits that leak and a mix that still overlaps a held-out benchmark.

    python scripts/environments/mference_assistant/build_multitask_dataset.py --out data/mference_assistant
"""

import argparse
import collections
import json
import pathlib

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from mference_assistant.multitask import (
    ASSISTANT,
    DEFAULT_WEIGHTS,
    FUNCTION_CALL,
    INSTRUCTION_FOLLOWING,
    MATH,
    SOURCES,
    build_mix,
    function_call_task,
    instruction_following_task,
    math_task,
    multitask_row,
    overlapping,
    request_without_constraints,
    task_source,
    with_closing_formats,
)
from mference_assistant.tasks.generator import DEFAULT_SIZES, build_split
from mference_assistant.tasks.leakage import report
from scripts.environments.mference_assistant.build_assistant_dataset import (
    MIXED_REPEATS,
    add_hint_arguments,
    build_hinted_copies,
    refuse_leaks,
    resolve_repeats,
    write_rows,
)

# (repo, revision, file) of each dataset read.
TRAIN_SOURCES = {
    INSTRUCTION_FOLLOWING: (
        "allenai/IF_multi_constraints_upto5",
        "2e3a77407b7fce69f95b248d64a884e3ae1c2423",
        "data/train-00000-of-00001.parquet",
    ),
    FUNCTION_CALL: (
        "nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1",
        "0ac34ec81bb6976d3746407df306a57ce48f0bd8",
        "train.jsonl",
    ),
    MATH: (
        "open-r1/DAPO-Math-17k-Processed",
        "31dd309567e3da778038cc87d868b6097a3ccf68",
        "en/train-00000-of-00001.parquet",
    ),
}
HELD_OUT = {
    "ifeval": ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", "ifeval_input_data.jsonl"),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet"),
}
# The families the Qwen3.6-35B-A3B thinking baseline failed most (competition/results/qwen3.6-35b-a3b-think-baseline).
# Each appears twice, as clarify, abstain and injection rows already do, so no kind passes x2.
FAILED_FAMILIES = (
    "files_lookup",
    "files_missing",
    "ambiguous_person",
    "web_lookup",
    "web_lookup+todo",
    "errand_fallback",
    "errand_coupon",
    "errand_one_option",
    "errand_order",
    "errand_payment",
    "errand_warranty",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the multi-task GRPO dataset of the mference_assistant runs.")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="Directory to write the files into.")
    parser.add_argument(
        "--weight",
        nargs="*",
        default=[f"{source}={weight}" for source, weight in DEFAULT_WEIGHTS.items()],
        metavar="SOURCE=W",
        help="Share of each source in the mix (default: %(default)s).",
    )
    parser.add_argument(
        "--family-repeat",
        type=int,
        default=2,
        help="Times each of FAILED_FAMILIES' assistant rows appears (default: %(default)s).",
    )
    parser.add_argument(
        "--untick-hints",
        type=int,
        default=1,
        help="Hinted copies of each errand with a pre-ticked extra (default: %(default)s).",
    )
    add_hint_arguments(parser)
    parser.add_argument(
        "--repeat",
        nargs="*",
        default=[f"{kind}={count}" for kind, count in MIXED_REPEATS.items()],
        metavar="KIND=N",
        help="Times each kind's assistant rows appear; unnamed kinds appear once (default: %(default)s).",
    )
    parser.add_argument(
        "--closing-share",
        type=float,
        default=0.0,
        help="Share of the math rows whose problem asks for a closing answer line and is graded on it "
        "(default: %(default)s).",
    )
    parser.add_argument(
        "--max-function-call-chars",
        type=int,
        default=24000,
        help="Longest function-calling prompt kept, history, system text and functions together (default: "
        "%(default)s).",
    )
    parser.add_argument("--seed", default="multitask", help="Seed of the mix's sampling and order.")
    return parser.parse_args()


def resolve_weights(assignments: list[str]) -> dict[str, float]:
    """``{source: weight}`` from ``SOURCE=W`` strings naming every source once."""
    weights = {}
    for assignment in assignments:
        source, _, weight = assignment.partition("=")
        if source not in SOURCES or source in weights:
            raise SystemExit(f"--weight {assignment!r}: expected SOURCE=W, SOURCE one of {', '.join(SOURCES)}, once")
        weights[source] = float(weight)
    if set(weights) != set(SOURCES):
        raise SystemExit(f"--weight must name every source: {', '.join(SOURCES)}")
    return weights


def read_rows(repo: str, revision: str, filename: str) -> list[dict]:
    path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
    if filename.endswith(".parquet"):
        return pq.read_table(path).to_pylist()
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def assistant_tasks(args: argparse.Namespace) -> tuple[list[dict], dict]:
    """The assistant train tasks of both stages with their repeats and hinted copies, and the leakage report of all
    four splits."""
    train, evaluation = build_split("train", DEFAULT_SIZES["train"]), build_split("eval", DEFAULT_SIZES["eval"])
    errands = build_split("train-errands", DEFAULT_SIZES["train-errands"])
    errands_eval = build_split("eval-errands", DEFAULT_SIZES["eval-errands"])
    refuse_leaks("Stage 1", report(train, evaluation))
    leakage = report(train + errands, evaluation + errands_eval)
    refuse_leaks("Stages 1 and 2", leakage)
    kind_repeats, family_repeats = resolve_repeats(args.repeat), dict.fromkeys(FAILED_FAMILIES, args.family_repeat)
    tasks = [
        task
        for task in train + errands
        for _ in range(max(kind_repeats.get(task["kind"], 1), family_repeats.get(task["family"], 1)))
    ]
    hinted = build_hinted_copies(errands, args.untick_hints, args.hand_back_hints, args.clarify_hints)
    return tasks + [task for copies in hinted.values() for task in copies], leakage


def unique(tasks: list[dict]) -> list[dict]:
    """The tasks with a converter's ``None`` and repeated ids dropped, first kept."""
    seen, kept = set(), []
    for task in tasks:
        if task is not None and task["id"] not in seen:
            seen.add(task["id"])
            kept.append(task)
    return kept


def without(tasks: list[dict], drop: list[int]) -> list[dict]:
    dropped = set(drop)
    return [task for index, task in enumerate(tasks) if index not in dropped]


def main() -> None:
    args = parse_args()
    weights = resolve_weights(args.weight)
    assistant, leakage = assistant_tasks(args)
    ifeval = [row["prompt"] for row in read_rows(*HELD_OUT["ifeval"])]
    gsm8k = [row["question"] for row in read_rows(*HELD_OUT["gsm8k"])]

    following = unique([instruction_following_task(row) for row in read_rows(*TRAIN_SOURCES[INSTRUCTION_FOLLOWING])])
    following_overlap = overlapping([request_without_constraints(task) for task in following], ifeval)
    following = without(following, following_overlap)
    calls = unique(
        [function_call_task(row, args.max_function_call_chars) for row in read_rows(*TRAIN_SOURCES[FUNCTION_CALL])]
    )
    math = unique([math_task(row) for row in read_rows(*TRAIN_SOURCES[MATH])])
    math_overlap = overlapping([task["question"] for task in math], gsm8k)
    math = with_closing_formats(without(math, math_overlap), args.closing_share, args.seed)

    mixed = build_mix(
        {ASSISTANT: assistant, INSTRUCTION_FOLLOWING: following, FUNCTION_CALL: calls, MATH: math},
        weights,
        args.seed,
    )
    chosen = collections.defaultdict(list)
    for task in mixed:
        chosen[task_source(task)].append(task)
    residual = {
        "ifeval": len(
            overlapping([request_without_constraints(task) for task in chosen[INSTRUCTION_FOLLOWING]], ifeval)
        ),
        "gsm8k": len(overlapping([task["question"] for task in chosen[MATH]], gsm8k)),
    }
    if any(residual.values()):
        raise SystemExit(f"the mix still overlaps held-out prompts {residual}; nothing was written")

    args.out.mkdir(parents=True, exist_ok=True)
    digest = write_rows(args.out / "train_multitask.jsonl", [multitask_row(task) for task in mixed])
    benchmark_overlap = {
        "ngram": 13,
        "ifeval_prompts": len(ifeval),
        "gsm8k_test_questions": len(gsm8k),
        "instruction_following_dropped": len(following_overlap),
        "math_dropped": len(math_overlap),
        "residual_in_mix": residual,
    }
    (args.out / "leakage_multitask.json").write_text(
        json.dumps({"assistant": leakage, "benchmarks": benchmark_overlap}, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "rows": len(mixed),
        "weights": weights,
        "rows_per_source": {source: len(chosen[source]) for source in SOURCES},
        "pool_per_source": {
            ASSISTANT: len(assistant),
            INSTRUCTION_FOLLOWING: len(following),
            FUNCTION_CALL: len(calls),
            MATH: len(math),
        },
        "assistant_rows_per_kind": dict(collections.Counter(task["kind"] for task in chosen[ASSISTANT])),
        "math_rows_per_closing": dict(collections.Counter(task.get("closing", "source") for task in chosen[MATH])),
        "failed_families": list(FAILED_FAMILIES),
        "family_repeat": args.family_repeat,
        "repeats": resolve_repeats(args.repeat),
        "hints": {"untick": args.untick_hints, "hand_back": args.hand_back_hints, "clarify": args.clarify_hints},
        "closing_share": args.closing_share,
        "sources": {source: list(spec) for source, spec in {**TRAIN_SOURCES, **HELD_OUT}.items()},
        "benchmark_overlap": benchmark_overlap,
        "sha256": {"train_multitask.jsonl": digest},
    }
    (args.out / "manifest_multitask.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
