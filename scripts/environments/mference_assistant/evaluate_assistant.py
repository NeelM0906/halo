#!/usr/bin/env python
"""Score a model on the held-out mference_assistant tasks through any OpenAI-compatible Chat Completions endpoint
(vLLM, SGLang, a local MferenceServer), three seeds by default. Writes ``report.json``, ``report.md`` and, with
``--save-episodes``, every transcript. Needs only the standard library.

    python scripts/environments/mference_assistant/evaluate_assistant.py \\
        --base-url http://localhost:8000/v1 --model Qwen/Qwen3.5-4B --out <results dir>

Without ``--tasks`` it rebuilds the held-out eval split from the generator, so no dataset download is needed;
``--tasks`` reads rows that ``build_assistant_dataset.py`` wrote (``eval.jsonl``) or fresh items in the same form.
``--split eval-errands`` scores the Stage 2 errands, with the browser offered and 20 turns per episode.
"""

import argparse
import json
import logging
import pathlib

from mference_assistant.catalog import build_toolset
from mference_assistant.evaluation import (
    add_endpoint_arguments,
    build_endpoint_config,
    evaluate,
    markdown,
    summarize,
    wait_for_endpoint,
)
from mference_assistant.tasks.generator import DEFAULT_SIZES, EVAL_SPLITS, STAGES, build_split, read_rl_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a served model on mference_assistant tasks.")
    add_endpoint_arguments(parser)
    parser.add_argument("--out", type=pathlib.Path, required=True, help="Directory for report.json and report.md.")
    parser.add_argument(
        "--tasks", type=pathlib.Path, default=None, help="JSONL of task rows; default: rebuild the eval split."
    )
    parser.add_argument(
        "--split", choices=EVAL_SPLITS, default="eval", help="Held-out split to score (default: %(default)s)."
    )
    parser.add_argument(
        "--eval-size", type=int, default=None, help="Eval split size to rebuild (default: the split's own size)."
    )
    parser.add_argument("--limit", type=int, default=0, help="Score only the first N tasks; 0 = all.")
    parser.add_argument("--seeds", type=int, default=3, help="Seeds per task, numbered from 0 (default: %(default)s).")
    parser.add_argument(
        "--surfaces", nargs="+", default=None, help="Surfaces whose tools are offered (default: the split's own)."
    )
    parser.add_argument("--workers", type=int, default=8, help="Episodes in flight at once (default: %(default)s).")
    parser.add_argument("--all-or-nothing", action="store_true", help="Score the objective without partial credit.")
    parser.add_argument("--save-episodes", action="store_true", help="Also write every transcript to episodes.jsonl.")
    args = parser.parse_args()
    stage = STAGES[args.split]
    args.eval_size = args.eval_size or DEFAULT_SIZES[args.split]
    args.max_turns = args.max_turns or stage.max_turns
    args.surfaces = args.surfaces or list(stage.surfaces)
    return args


def _load_tasks(args: argparse.Namespace) -> list[dict]:
    if args.tasks is None:
        tasks = build_split(args.split, args.eval_size)
    else:
        tasks = read_rl_rows(args.tasks.read_text(encoding="utf-8"))
    return tasks[: args.limit] if args.limit else tasks


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = build_endpoint_config(args)
    if args.wait_for_server:
        wait_for_endpoint(args.base_url, args.wait_for_server, args.api_key, args.server_exit_file)
    tasks = _load_tasks(args)
    toolset = build_toolset(tuple(args.surfaces))
    results = evaluate(
        tasks,
        toolset,
        config,
        seeds=list(range(args.seeds)),
        max_turns=args.max_turns,
        workers=args.workers,
        partial_credit=not args.all_or_nothing,
    )
    summary = summarize(results, config, args.max_turns)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out / "report.md").write_text(markdown(summary), encoding="utf-8")
    if args.save_episodes:
        with (args.out / "episodes.jsonl").open("w", encoding="utf-8") as handle:
            for result in results:
                handle.write(json.dumps(result.to_dict(with_messages=True), ensure_ascii=False) + "\n")
    print(markdown(summary))


if __name__ == "__main__":
    main()
