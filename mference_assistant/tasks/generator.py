"""Deterministic splits: which families a split holds (by kind weight, round-robin within a kind), the seed each task
is built from (train and eval seed ranges never meet), and the rows the trainers read."""

from __future__ import annotations

import json
import random

from mference_assistant.catalog import STAGE1_SURFACES, build_toolset
from mference_assistant.oracle import solve
from mference_assistant.tasks.families import FAMILIES, KINDS, FamilyEntry
from mference_assistant.tasks.vocabulary import SPLITS, build_vocabulary
from mference_assistant.tasks.worlds import WorldBuilder

SPLIT_SEED_BASE = {"train": 0, "eval": 10_000_000}
# A split never holds more tasks than this, so its seeds stay inside its own range.
MAX_TASKS = 1_000_000
DEFAULT_SIZES = {"train": 1000, "eval": 144}
KIND_WEIGHTS = {"single": 0.38, "chain": 0.24, "injection": 0.16, "abstain": 0.08, "clarify": 0.08, "privacy": 0.06}


def kind_counts(total: int) -> dict[str, int]:
    """Tasks per kind for a split of ``total``, by largest remainder so they sum to ``total``."""
    if set(KIND_WEIGHTS) != set(KINDS):
        raise ValueError(f"KIND_WEIGHTS keys {sorted(KIND_WEIGHTS)} must be exactly the kinds {sorted(KINDS)}")
    exact = {kind: total * weight for kind, weight in KIND_WEIGHTS.items()}
    counts = {kind: int(value) for kind, value in exact.items()}
    by_remainder = sorted(exact, key=lambda kind: (exact[kind] - counts[kind], kind), reverse=True)
    for kind in by_remainder[: total - sum(counts.values())]:
        counts[kind] += 1
    return counts


def schedule(split: str, total: int) -> list[FamilyEntry]:
    """The family of every task in the split, in a fixed shuffled order."""
    entries: list[FamilyEntry] = []
    for kind, count in kind_counts(total).items():
        members = [entry for entry in FAMILIES if entry.kind == kind]
        entries += [members[index % len(members)] for index in range(count)]
    random.Random(f"schedule:{split}:{total}").shuffle(entries)
    return entries


def build_task(split: str, index: int, entry: FamilyEntry) -> dict:
    if not 0 <= index < MAX_TASKS:
        raise ValueError(f"task index {index} is outside 0..{MAX_TASKS - 1}")
    seed = SPLIT_SEED_BASE[split] + index
    builder = WorldBuilder(random.Random(seed), build_vocabulary(split), seed)
    spec = entry.build(builder, split)
    task = spec.to_dict(builder.finish())
    task.update(id=f"{split}-{index:05d}", split=split, seed=seed)
    return task


def build_split(split: str, total: int) -> list[dict]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    return [build_task(split, index, entry) for index, entry in enumerate(schedule(split, total))]


def rl_row(task: dict) -> dict:
    """A GRPO / eval row: the request as ``prompt`` and the task (without its oracle) as JSON in ``answer``."""
    graded = {key: value for key, value in task.items() if key != "oracle"}
    return {
        "id": task["id"],
        "prompt": task["prompt"],
        "answer": json.dumps(graded, ensure_ascii=False),
        "family": task["family"],
        "kind": task["kind"],
        "surfaces": task["surfaces"],
    }


def read_rl_rows(text: str) -> list[dict]:
    """The tasks of JSONL ``rl_row`` rows, the inverse of ``rl_row`` (without the oracle it drops)."""
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return [json.loads(row["answer"]) if isinstance(row["answer"], str) else row["answer"] for row in rows]


def sft_row(task: dict, surfaces: tuple[str, ...] = STAGE1_SURFACES) -> dict:
    """An SFT row: the oracle transcript, call arguments as mappings, with the run's tool schemas."""
    toolset = build_toolset(surfaces)
    messages, _ = solve(task, toolset, arguments_as_text=False)
    return {
        "id": task["id"],
        "messages": messages,
        "tools": toolset.openai_tools(),
        "family": task["family"],
        "kind": task["kind"],
    }
