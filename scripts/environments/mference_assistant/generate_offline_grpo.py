#!/usr/bin/env python
"""Sample turn-level offline GRPO groups of mference_assistant train tasks from a served policy (any OpenAI-compatible
Chat Completions endpoint) and score them with the environment's grader. Writes ``rows.jsonl`` (the
``prompt`` / ``completions`` / ``rewards`` rows ``scripts/training/grpo/offline.py`` reads, with ``tools`` and
``reasoning_effort`` columns), ``episodes.jsonl`` (every sampled transcript) and ``summary.json``. Standard library only.

    python scripts/environments/mference_assistant/generate_offline_grpo.py \\
        --base-url http://localhost:8000/v1 --model thinkingmachines/Inkling-2-Mini --reasoning-effort low \\
        --carry-reasoning --tasks data/mference_assistant/train_mixed.jsonl --limit 400 --out <dir>

Each task is played as the evaluator plays its split (Stage 1: its surfaces, 12 turns; errands: the browser too, 20
turns). Only train rows are accepted: ``--tasks`` refuses a held-out split's task.
"""

import argparse
import json
import logging
import pathlib
import statistics
from collections import Counter

from mference_assistant.evaluation import add_endpoint_arguments, build_endpoint_config, wait_for_endpoint
from mference_assistant.offline_grpo import GroupPlan, sample_groups
from mference_assistant.tasks.generator import EVAL_SPLITS, read_rl_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample and score offline GRPO groups of mference_assistant tasks.")
    add_endpoint_arguments(parser)
    parser.add_argument("--out", type=pathlib.Path, required=True, help="Directory for rows.jsonl and episodes.jsonl.")
    parser.add_argument("--tasks", type=pathlib.Path, required=True, help="JSONL of train task rows (rl_row form).")
    parser.add_argument("--offset", type=int, default=0, help="Skip the first N task rows (default: %(default)s).")
    parser.add_argument("--limit", type=int, default=0, help="Use only N task rows after the offset; 0 = all.")
    parser.add_argument("--generations", type=int, default=4, help="Turns per group (default: %(default)s).")
    parser.add_argument("--branches", type=int, default=2, help="Later-turn groups per task (default: %(default)s).")
    parser.add_argument(
        "--final-reply",
        action="store_true",
        help="Spend each task's first branch on a root's closing reply rather than a random later turn.",
    )
    parser.add_argument("--round", type=int, default=0, help="Sampling round, offsetting every seed (default: 0).")
    parser.add_argument("--workers", type=int, default=32, help="Episodes in flight at once (default: %(default)s).")
    parser.add_argument("--all-or-nothing", action="store_true", help="Score the objective without partial credit.")
    args = parser.parse_args()
    if args.generations < 2:
        parser.error("--generations must be at least 2: a group of one carries no advantage")
    return args


def _load_tasks(args: argparse.Namespace) -> list[dict]:
    tasks = read_rl_rows(args.tasks.read_text(encoding="utf-8"))
    held_out = sorted({task["split"] for task in tasks} & set(EVAL_SPLITS))
    if held_out:
        raise SystemExit(f"{args.tasks} holds held-out tasks ({', '.join(held_out)}); sample train rows only")
    tasks = tasks[args.offset :]
    return tasks[: args.limit] if args.limit else tasks


def _summary(rows: list[dict], episodes: list[dict], args: argparse.Namespace) -> dict:
    rewards = [reward for row in rows for reward in row["rewards"]]
    return {
        "tasks_file": str(args.tasks),
        "offset": args.offset,
        "tasks": len({row["task_id"] for row in rows}),
        "rows": len(rows),
        "rows_with_signal": sum(max(row["rewards"]) > min(row["rewards"]) for row in rows),
        "rows_by_turn": dict(sorted(Counter(row["turn"] for row in rows).items())),
        "episodes": len(episodes),
        "episode_success": round(statistics.fmean(e["grade"]["success"] for e in episodes), 4) if episodes else None,
        "request_errors": sum(e["error"] is not None for e in episodes),
        "reward_mean": round(statistics.fmean(rewards), 4) if rewards else None,
        "plan": {
            "generations": args.generations,
            "branches": args.branches,
            "final_reply": args.final_reply,
            "round": args.round,
        },
        "sampling": {
            "model": args.model,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "reasoning_effort": args.reasoning_effort,
            "carry_reasoning": args.carry_reasoning,
            "max_turns": args.max_turns or "per split",
        },
    }


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = build_endpoint_config(args)
    if args.wait_for_server:
        wait_for_endpoint(args.base_url, args.wait_for_server, args.api_key, args.server_exit_file)
    plan = GroupPlan(
        generations=args.generations,
        branches=args.branches,
        max_turns=args.max_turns,
        partial_credit=not args.all_or_nothing,
        seed=args.round,
        final_reply=args.final_reply,
    )
    rows, episodes = sample_groups(_load_tasks(args), config, plan, workers=args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, records in (("rows.jsonl", rows), ("episodes.jsonl", episodes)):
        with (args.out / name).open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = _summary(rows, episodes, args)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
