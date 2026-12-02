#!/usr/bin/env python
"""Rescore saved mference_assistant episodes under the current graders, without sampling again: each transcript's
tool calls are replayed on a fresh world of its task and the end state is graded. Writes ``report.json`` and
``report.md`` with the sampling settings of the run that produced the episodes. Needs only the standard library.

    python scripts/environments/mference_assistant/rescore_assistant.py \\
        --episodes <run>/episodes.jsonl --report <run>/report.json --out <results dir>
"""

import argparse
import json
import pathlib

from mference_assistant.catalog import STAGE1_SURFACES, build_toolset
from mference_assistant.evaluation import EndpointConfig, EpisodeResult, markdown, regrade, summarize
from mference_assistant.tasks.generator import DEFAULT_SIZES, build_split, read_rl_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rescore saved mference_assistant episodes.")
    parser.add_argument("--episodes", type=pathlib.Path, required=True, help="episodes.jsonl of an evaluator run.")
    parser.add_argument("--report", type=pathlib.Path, required=True, help="report.json of the same run.")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="Directory for the new report.")
    parser.add_argument(
        "--tasks",
        type=pathlib.Path,
        default=None,
        help="JSONL of the run's task rows; default: rebuild the eval split.",
    )
    parser.add_argument(
        "--eval-size",
        type=int,
        default=DEFAULT_SIZES["eval"],
        help="Eval split size to rebuild (default: %(default)s).",
    )
    parser.add_argument(
        "--surfaces", nargs="+", default=list(STAGE1_SURFACES), help="Surfaces whose tools the run offered."
    )
    parser.add_argument("--all-or-nothing", action="store_true", help="Score the objective without partial credit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    previous = json.loads(args.report.read_text(encoding="utf-8"))
    sampling = previous["sampling"]
    config = EndpointConfig(
        base_url=previous["base_url"],
        model=previous["model"],
        temperature=sampling["temperature"],
        top_p=sampling["top_p"],
        max_tokens=sampling["max_tokens"],
        thinking=sampling["thinking"],
        reasoning_effort=sampling["reasoning_effort"],
        extra_body=sampling["extra_body"],
    )
    tasks = (
        build_split("eval", args.eval_size)
        if args.tasks is None
        else read_rl_rows(args.tasks.read_text(encoding="utf-8"))
    )
    by_id = {task["id"]: task for task in tasks}
    toolset = build_toolset(tuple(args.surfaces))
    results = []
    for line in args.episodes.read_text(encoding="utf-8").splitlines():
        result = EpisodeResult.from_dict(json.loads(line))
        result.grade = regrade(result, by_id[result.task_id], toolset, partial_credit=not args.all_or_nothing)
        results.append(result)
    summary = summarize(results, config, sampling["max_turns"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out / "report.md").write_text(markdown(summary), encoding="utf-8")
    print(markdown(summary))


if __name__ == "__main__":
    main()
