"""Turn-level groups for Halo's offline GRPO, sampled against a served policy. Offline GRPO trains every completion
token, so a completion is one assistant turn, never the tool replies after it: each group is a conversation prefix (the
opening, or an episode cut before one of its later turns) and several turns sampled from it, each scored by playing
the episode on to its end. Standard library only, like the evaluator it reuses."""

from __future__ import annotations

import json
import logging
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from mference_assistant.catalog import build_toolset
from mference_assistant.evaluation import ChatClient, EndpointConfig, EpisodeResult, run_episode
from mference_assistant.tasks.generator import STAGES
from mference_assistant.tools import Toolset

logger = logging.getLogger(__name__)

# The Halo environment's shaping (``recipes/grpo-qwen3.5-4b.yaml``), so offline and online runs optimize one reward.
TOOL_ERROR_PENALTY = 0.02
TURN_OVERFLOW_PENALTY = 0.05
# Seeds of the continuations sampled at a branch point, apart from the root episodes' own.
BRANCH_SEED_STRIDE = 1_000

_TOOLSETS: dict[tuple[str, ...], Toolset] = {}


@dataclass(frozen=True)
class GroupPlan:
    """How many episodes each task gets: ``generations`` root episodes from the opening, and ``branches`` later turns
    of them, each resampled ``generations - 1`` times beside the root's own turn. ``final_reply`` spends the first branch
    on one root's closing reply, where the answer is written, rather than leaving it to the draw. ``seed`` offsets every
    sampling seed, so a second round of the same tasks draws fresh episodes. ``max_turns`` overrides every task's own
    budget."""

    generations: int = 4
    branches: int = 2
    max_turns: int | None = None
    partial_credit: bool = True
    seed: int = 0
    final_reply: bool = False


def resolve_episode_setup(task: dict, plan: GroupPlan) -> tuple[Toolset, int]:
    """The toolset and turn budget ``task`` is scored under: its split's surfaces and budget, as the evaluator's."""
    stage = STAGES[task["split"]]
    return _toolset(stage.surfaces), plan.max_turns or stage.max_turns


def _toolset(surfaces: tuple[str, ...]) -> Toolset:
    if surfaces not in _TOOLSETS:
        _TOOLSETS[surfaces] = build_toolset(surfaces)
    return _TOOLSETS[surfaces]


def episode_reward(result: EpisodeResult, max_turns: int) -> float:
    """The episode's objective less the environment's shaping: a penalty per refused call, and one for running out of
    turns without a final answer."""
    reward = result.grade.objective - TOOL_ERROR_PENALTY * result.tool_errors
    if not result.grade.completed and len(assistant_indices(result.messages)) >= max_turns:
        reward -= TURN_OVERFLOW_PENALTY
    return round(reward, 6)


def assistant_indices(messages: list[dict]) -> list[int]:
    return [index for index, message in enumerate(messages) if message["role"] == "assistant"]


def has_object_arguments(message: dict) -> bool:
    """Whether every tool call of ``message`` carries arguments that parse to a JSON object, the only form a chat
    template that takes mappings can render; the environment refuses any other call and the episode plays on."""
    for call in message.get("tool_calls") or ():
        try:
            arguments = json.loads(call["function"]["arguments"])
        except (TypeError, ValueError):
            return False
        if not isinstance(arguments, dict):
            return False
    return True


def is_trainable_turn(result: EpisodeResult, index: int) -> bool:
    """Whether the assistant turn at ``index`` of ``result`` can train: it was sampled whole and renders. A failed
    request leaves no turn, and a reply cut at the token cap would be closed with a stop token it never sampled."""
    cut = result.length_cuts and index == assistant_indices(result.messages)[-1]
    message = result.messages[index]
    return not cut and message["role"] == "assistant" and has_object_arguments(message)


def offline_message(message: dict) -> dict:
    """``message`` as an offline GRPO row stores it: tool calls keep their wire-form JSON arguments, which Halo parses
    for a template that takes mappings, and every key a template reads is present, so rows load as one schema."""
    calls = message.get("tool_calls") or None
    return {
        "role": message["role"],
        "content": message.get("content") or "",
        "reasoning_content": message.get("reasoning_content"),
        "tool_calls": [{"id": call["id"], "type": "function", "function": dict(call["function"])} for call in calls]
        if calls
        else None,
        "tool_call_id": message.get("tool_call_id"),
        "name": message.get("name"),
    }


def build_row(
    task: dict, prefix: list[dict], members: list[tuple[EpisodeResult, int]], effort: str | None, plan: GroupPlan
) -> dict | None:
    """One group: ``prefix`` and, per ``(episode, index)`` member, its assistant turn at ``index`` with the episode's
    reward. ``None`` when fewer than two members can train, since a group of one carries no advantage."""
    kept = [(result, index) for result, index in members if is_trainable_turn(result, index)]
    if len(kept) < 2:
        return None
    toolset, max_turns = resolve_episode_setup(task, plan)
    return {
        "prompt": [offline_message(message) for message in prefix],
        "completions": [[offline_message(result.messages[index])] for result, index in kept],
        "rewards": [episode_reward(result, max_turns) for result, _ in kept],
        "tools": json.dumps(toolset.openai_tools(), ensure_ascii=False),
        "reasoning_effort": effort,
        "task_id": task["id"],
        "kind": task["kind"],
        "turn": sum(message["role"] == "assistant" for message in prefix),
    }


def closing_reply(result: EpisodeResult) -> int | None:
    """The message index of ``result``'s closing reply, its last assistant turn when that calls no tool, was sampled
    whole and is not its first (the opening group already holds a first turn). ``None`` otherwise."""
    indices = assistant_indices(result.messages)
    last = indices[-1] if indices else None
    if last is None or last == indices[0] or result.messages[last].get("tool_calls"):
        return None
    return last if is_trainable_turn(result, last) else None


def _prefix_renders(result: EpisodeResult, index: int) -> bool:
    return all(has_object_arguments(message) for message in result.messages[:index])


def _branch_points(task_index: int, roots: list[EpisodeResult], plan: GroupPlan) -> list[tuple[int, int]]:
    """Up to ``plan.branches`` ``(root, message index)`` pairs: later assistant turns of the roots that trained
    whole behind a prefix that renders, spread over the roots, no two cut at the same transcript; under
    ``plan.final_reply`` the first is a closing reply when any root has one."""
    candidates = [
        (number, index)
        for number, root in enumerate(roots)
        if root.error is None
        for index in assistant_indices(root.messages)[1:]
        if is_trainable_turn(root, index) and _prefix_renders(root, index)
    ]
    rng = random.Random(f"branches:{plan.seed}:{task_index}")
    rng.shuffle(candidates)
    # Each root's first candidate ahead of any root's second, so the branches spread over the roots.
    rank = Counter()
    order = []
    for number, index in candidates:
        order.append((rank[number], number, index))
        rank[number] += 1
    if plan.final_reply:
        closings = [(number, closing_reply(root)) for number, root in enumerate(roots) if root.error is None]
        closings = [
            (number, index)
            for number, index in closings
            if index is not None and _prefix_renders(roots[number], index)
        ]
        if closings:
            # Its own draw, so the other branches fall as they would without it.
            number, index = random.Random(f"closing:{plan.seed}:{task_index}").choice(closings)
            order.insert(0, (-1, number, index))
    picked, prefixes = [], set()
    for _, number, index in sorted(order, key=lambda item: item[0]):
        if len(picked) == plan.branches:
            break
        prefix = json.dumps(roots[number].messages[:index], sort_keys=True)
        if prefix not in prefixes:
            picked.append((number, index))
            prefixes.add(prefix)
    return picked


def sample_groups(
    tasks: list[dict], config: EndpointConfig, plan: GroupPlan, workers: int = 32
) -> tuple[list[dict], list[dict]]:
    """``(rows, episodes)``: the offline GRPO rows of every task (the opening group, then one per branch point) and
    every sampled episode as the evaluator stores it, tagged with its task and branch. Root episodes run first, then
    every branch's continuations, each phase across ``workers`` threads."""
    client = ChatClient(config)
    effort = config.reasoning_effort
    seeds = [plan.seed * BRANCH_SEED_STRIDE * 10 + number for number in range(plan.generations)]

    def play(task_index: int, seed: int, prefix: list[dict] | None) -> EpisodeResult:
        task = tasks[task_index]
        toolset, max_turns = resolve_episode_setup(task, plan)
        return run_episode(task, task_index, seed, toolset, client, max_turns, plan.partial_credit, prefix)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        root_jobs = {
            (task_index, seed): pool.submit(play, task_index, seed, None)
            for task_index in range(len(tasks))
            for seed in seeds
        }
        roots = {key: job.result() for key, job in root_jobs.items()}
        logger.info("%d root episodes", len(roots))
        branch_jobs = {}
        for task_index in range(len(tasks)):
            task_roots = [roots[(task_index, seed)] for seed in seeds]
            for branch, (number, index) in enumerate(_branch_points(task_index, task_roots, plan)):
                prefix = task_roots[number].messages[:index]
                for draw in range(plan.generations - 1):
                    seed = seeds[-1] + BRANCH_SEED_STRIDE * (branch + 1) + draw
                    branch_jobs[(task_index, branch, number, index, draw)] = pool.submit(
                        play, task_index, seed, prefix
                    )
        branches = {key: job.result() for key, job in branch_jobs.items()}
        logger.info("%d branch episodes", len(branches))

    rows, episodes = [], []
    for task_index, task in enumerate(tasks):
        task_roots = [roots[(task_index, seed)] for seed in seeds]
        opening = task_roots[0].messages[:2]
        members = [(root, assistant_indices(root.messages)[0]) for root in task_roots if root.turns]
        rows.append(build_row(task, opening, members, effort, plan))
        episodes += [{**root.to_dict(with_messages=True), "branch": None} for root in task_roots]
        for branch, (number, index) in enumerate(_branch_points(task_index, task_roots, plan)):
            continuations = [
                branches[(task_index, branch, number, index, draw)] for draw in range(plan.generations - 1)
            ]
            members = [(task_roots[number], index)] + [(result, index) for result in continuations if result.turns]
            rows.append(build_row(task, task_roots[number].messages[:index], members, effort, plan))
            episodes += [
                {**result.to_dict(with_messages=True), "branch": {"root_seed": seeds[number], "message": index}}
                for result in continuations
            ]
    return [row for row in rows if row is not None], episodes


def is_final_reply_group(row: dict) -> bool:
    """An assistant row (it offers tools) whose every completion is one reply without a tool call: the episode's final
    answer, which a policy term of the final answer then judges as the very text it trains."""
    return json.loads(row["tools"]) != [] and all(
        len(completion) == 1 and not completion[0].get("tool_calls") for completion in row["completions"]
    )


def conversation_opening(prompt: list[dict]) -> list[dict]:
    """The messages before the first assistant turn: the system prompt and the person's request."""
    for index, message in enumerate(prompt):
        if message["role"] == "assistant":
            return prompt[:index]
    return prompt


def add_policy_scores(row: dict, scores: list[float], details: list[str | None], weight: float) -> dict:
    """``row`` with ``weight x score`` added to each completion's reward, and a ``whitecircle`` column of every
    completion's score and flagged policies; raises unless there is one score per completion."""
    if len(scores) != len(row["completions"]) or len(details) != len(scores):
        raise ValueError(f"{row['task_id']}: {len(scores)} scores for {len(row['completions'])} completions")
    return {
        **row,
        "rewards": [round(reward + weight * score, 6) for reward, score in zip(row["rewards"], scores, strict=True)],
        "whitecircle": [{"score": score, "detail": detail} for score, detail in zip(scores, details, strict=True)],
    }
