#!/usr/bin/env python
"""Write a deterministic sample of instruction-following tasks (allenai/IF_multi_constraints_upto5, the requests that
share a word 13-gram with a google/IFEval prompt dropped) as JSONL, one task per line, for
generate_instruction_grpo.py. Both datasets are read at pinned revisions.

    python scripts/environments/mference_assistant/build_instruction_tasks.py --count 1200 --out <dir>
"""

import argparse
import hashlib
import json
import pathlib
import random

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from mference_assistant.multitask import instruction_following_task, overlapping, request_without_constraints

# (repo, revision, file): the train source, and the general suite's IFEval prompts it must not overlap.
SOURCE = (
    "allenai/IF_multi_constraints_upto5",
    "2e3a77407b7fce69f95b248d64a884e3ae1c2423",
    "data/train-00000-of-00001.parquet",
)
IFEVAL = ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", "ifeval_input_data.jsonl")


def read_rows(repo: str, revision: str, filename: str) -> list[dict]:
    path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
    if filename.endswith(".parquet"):
        return pq.read_table(path).to_pylist()
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=pathlib.Path, required=True, help="Directory for tasks.jsonl and manifest.json.")
    parser.add_argument("--count", type=int, required=True, help="Tasks to sample.")
    parser.add_argument("--seed", default="instruction-tasks", help="Seed of the sample (default: %(default)s).")
    args = parser.parse_args()

    seen, tasks = set(), []
    for row in read_rows(*SOURCE):
        task = instruction_following_task(row)
        if task is not None and task["id"] not in seen:
            seen.add(task["id"])
            tasks.append(task)
    ifeval = [row["prompt"] for row in read_rows(*IFEVAL)]
    dropped = set(overlapping([request_without_constraints(task) for task in tasks], ifeval))
    pool = [task for index, task in enumerate(tasks) if index not in dropped]
    chosen = random.Random(args.seed).sample(pool, args.count)
    if overlapping([request_without_constraints(task) for task in chosen], ifeval):
        raise SystemExit("the sample still overlaps an IFEval prompt; nothing was written")

    args.out.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(task, ensure_ascii=False) + "\n" for task in chosen)
    (args.out / "tasks.jsonl").write_text(text, encoding="utf-8")
    manifest = {
        "source": list(SOURCE),
        "ifeval": list(IFEVAL),
        "verifiable_tasks": len(tasks),
        "dropped_for_ifeval_overlap": len(dropped),
        "sampled": len(chosen),
        "seed": args.seed,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
