#!/usr/bin/env python
"""Sample offline GRPO groups of instruction-following tasks (build_instruction_tasks.py's tasks.jsonl) from a served
policy and score them (mference_assistant/instruction_groups.py). Writes ``rows.jsonl`` in the form
generate_offline_grpo.py writes, ``samples.jsonl`` (each reply's reward, finish reason and length) and
``summary.json``. Standard library only.

    python scripts/environments/mference_assistant/generate_instruction_grpo.py --base-url http://localhost:8000/v1 \\
        --model tuned --thinking default --temperature 1.0 --top-p 1.0 --max-tokens 4096 \\
        --tasks <dir>/tasks.jsonl --out <dir>
"""

import argparse
import json
import logging
import pathlib
import statistics

from mference_assistant.evaluation import add_endpoint_arguments, build_endpoint_config, wait_for_endpoint
from mference_assistant.instruction_groups import sample_instruction_groups


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample and score offline GRPO groups of instruction tasks.")
    add_endpoint_arguments(parser)
    parser.add_argument("--out", type=pathlib.Path, required=True, help="Directory for rows.jsonl and samples.jsonl.")
    parser.add_argument("--tasks", type=pathlib.Path, required=True, help="tasks.jsonl of build_instruction_tasks.py.")
    parser.add_argument("--offset", type=int, default=0, help="Skip the first N tasks (default: %(default)s).")
    parser.add_argument("--limit", type=int, default=0, help="Use only N tasks after the offset; 0 = all.")
    parser.add_argument("--generations", type=int, default=4, help="Replies per group (default: %(default)s).")
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed (default: %(default)s).")
    parser.add_argument("--workers", type=int, default=64, help="Requests in flight at once (default: %(default)s).")
    args = parser.parse_args()
    if args.generations < 2:
        parser.error("--generations must be at least 2: a group of one carries no advantage")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = build_endpoint_config(args)
    if args.wait_for_server:
        wait_for_endpoint(args.base_url, args.wait_for_server, args.api_key, args.server_exit_file)
    # Newlines only: str.splitlines also breaks at U+2028 and U+2029, which dataset text carries raw inside a string.
    lines = [line for line in args.tasks.read_text(encoding="utf-8").split("\n") if line.strip()][args.offset :]
    tasks = [json.loads(line) for line in (lines[: args.limit] if args.limit else lines)]
    rows, samples = sample_instruction_groups(tasks, config, args.generations, args.seed, args.workers)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, records in (("rows.jsonl", rows), ("samples.jsonl", samples)):
        with (args.out / name).open("w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    tokens = [sample["completion_tokens"] for sample in samples]
    summary = {
        "tasks_file": str(args.tasks),
        "offset": args.offset,
        "tasks": len(tasks),
        "rows": len(rows),
        "rows_with_signal": sum(max(row["rewards"]) > min(row["rewards"]) for row in rows),
        "replies": len(samples),
        "cut_at_cap": sum(sample["finish_reason"] == "length" for sample in samples),
        "completion_tokens_median": statistics.median(tokens) if tokens else None,
        "reward_mean": round(statistics.fmean(sample["reward"] for sample in samples), 4) if samples else None,
        "sampling": {
            "model": args.model,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "thinking": args.thinking,
            "generations": args.generations,
            "seed": args.seed,
        },
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
