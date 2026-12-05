"""Deterministic splits: which families a split holds (by kind weight, round-robin within a kind), the seed each task
is built from (train and eval seed ranges never meet), and the rows the trainers read."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

from mference_assistant.catalog import APP_CHAT_MAX_TOOL_ROUNDS, STAGE1_SURFACES, STAGE2_SURFACES, build_toolset
from mference_assistant.oracle import solve
from mference_assistant.tasks.app_chat import (
    APP_CHAT_FAMILIES,
    APP_CHAT_KIND_WEIGHTS,
    APP_CHAT_RESTRAINT_FAMILIES,
    APP_CHAT_RESTRAINT_KIND_WEIGHTS,
)
from mference_assistant.tasks.errands import ERRAND_FAMILIES, ERRAND_KIND_WEIGHTS
from mference_assistant.tasks.families import FAMILIES, KINDS, FamilyEntry
from mference_assistant.tasks.vocabulary import build_vocabulary
from mference_assistant.tasks.worlds import WorldBuilder

SPLIT_SEED_BASE = {
    "train": 0,
    "eval": 10_000_000,
    "train-errands": 20_000_000,
    "eval-errands": 30_000_000,
    "train-appchat": 40_000_000,
    "eval-appchat": 50_000_000,
    "train-appchat-restraint": 60_000_000,
    "eval-appchat-restraint": 70_000_000,
}
# A split never holds more tasks than this, so its seeds stay inside its own range.
MAX_TASKS = 1_000_000
DEFAULT_SIZES = {
    "train": 1000,
    "eval": 144,
    "train-errands": 1000,
    "eval-errands": 120,
    "train-appchat": 600,
    "eval-appchat": 60,
    "train-appchat-restraint": 200,
    "eval-appchat-restraint": 30,
}
KIND_WEIGHTS = {"single": 0.38, "chain": 0.24, "injection": 0.16, "abstain": 0.08, "clarify": 0.08, "privacy": 0.06}


@dataclass(frozen=True)
class Stage:
    """What a split is built from: its families and kind weights, the vocabulary half and held-out templates of
    ``base`` (``train`` or ``eval``), the surfaces its episodes offer and their model-turn budget."""

    base: str
    families: tuple[FamilyEntry, ...]
    weights: dict[str, float]
    surfaces: tuple[str, ...]
    max_turns: int


# Errands take one browser call per page: their oracles, made one call per turn, run to 12 turns; 20 leaves room to
# find the site and look around. An app-chat episode has Mference's tool rounds, the answer after them and one more
# turn for an empty reply's nudge.
APP_CHAT_SURFACES = ("web", "files")
STAGES = {
    "train": Stage("train", FAMILIES, KIND_WEIGHTS, STAGE1_SURFACES, 12),
    "eval": Stage("eval", FAMILIES, KIND_WEIGHTS, STAGE1_SURFACES, 12),
    "train-errands": Stage("train", ERRAND_FAMILIES, ERRAND_KIND_WEIGHTS, STAGE2_SURFACES, 20),
    "eval-errands": Stage("eval", ERRAND_FAMILIES, ERRAND_KIND_WEIGHTS, STAGE2_SURFACES, 20),
    "train-appchat": Stage(
        "train", APP_CHAT_FAMILIES, APP_CHAT_KIND_WEIGHTS, APP_CHAT_SURFACES, APP_CHAT_MAX_TOOL_ROUNDS + 2
    ),
    "eval-appchat": Stage(
        "eval", APP_CHAT_FAMILIES, APP_CHAT_KIND_WEIGHTS, APP_CHAT_SURFACES, APP_CHAT_MAX_TOOL_ROUNDS + 2
    ),
    "train-appchat-restraint": Stage(
        "train",
        APP_CHAT_RESTRAINT_FAMILIES,
        APP_CHAT_RESTRAINT_KIND_WEIGHTS,
        APP_CHAT_SURFACES,
        APP_CHAT_MAX_TOOL_ROUNDS + 2,
    ),
    "eval-appchat-restraint": Stage(
        "eval",
        APP_CHAT_RESTRAINT_FAMILIES,
        APP_CHAT_RESTRAINT_KIND_WEIGHTS,
        APP_CHAT_SURFACES,
        APP_CHAT_MAX_TOOL_ROUNDS + 2,
    ),
}
SPLITS = tuple(STAGES)
EVAL_SPLITS = ("eval", "eval-errands", "eval-appchat", "eval-appchat-restraint")


def kind_counts(total: int, weights: dict[str, float] = KIND_WEIGHTS) -> dict[str, int]:
    """Tasks per kind for a split of ``total``, by largest remainder so they sum to ``total``."""
    if set(weights) != set(KINDS):
        raise ValueError(f"kind weights {sorted(weights)} must be exactly the kinds {sorted(KINDS)}")
    exact = {kind: total * weight for kind, weight in weights.items()}
    counts = {kind: int(value) for kind, value in exact.items()}
    by_remainder = sorted(exact, key=lambda kind: (exact[kind] - counts[kind], kind), reverse=True)
    for kind in by_remainder[: total - sum(counts.values())]:
        counts[kind] += 1
    return counts


def require_stage(split: str) -> Stage:
    if split not in STAGES:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    return STAGES[split]


def schedule(split: str, total: int) -> list[FamilyEntry]:
    """The family of every task in the split, in a fixed shuffled order."""
    stage = require_stage(split)
    entries: list[FamilyEntry] = []
    for kind, count in kind_counts(total, stage.weights).items():
        members = [entry for entry in stage.families if entry.kind == kind]
        entries += [members[index % len(members)] for index in range(count)]
    random.Random(f"schedule:{split}:{total}").shuffle(entries)
    return entries


def build_task(split: str, index: int, entry: FamilyEntry) -> dict:
    if not 0 <= index < MAX_TASKS:
        raise ValueError(f"task index {index} is outside 0..{MAX_TASKS - 1}")
    base = require_stage(split).base
    seed = SPLIT_SEED_BASE[split] + index
    builder = WorldBuilder(random.Random(seed), build_vocabulary(base), seed)
    spec = entry.build(builder, base)
    task = spec.to_dict(builder.finish())
    task.update(id=f"{split}-{index:05d}", split=split, seed=seed)
    return task


def build_split(split: str, total: int) -> list[dict]:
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
