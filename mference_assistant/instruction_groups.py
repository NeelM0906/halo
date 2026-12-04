"""Offline GRPO groups of instruction-following requests: several replies to one request, sampled from a served policy
under the general suite's token cap. A reply earns the share of its constraints it meets, nothing when the cap cut it,
less a penalty over the cap's last quarter, so a group ranks the reply that finishes well inside the cap first.
Standard library only, like the evaluator it reuses."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from mference_assistant.evaluation import ChatClient, EndpointConfig, EndpointError, request_seed
from mference_assistant.offline_grpo import offline_message
from mference_assistant.verifiers.instruction_following import follows_all

logger = logging.getLogger(__name__)

# The share of ``max_tokens`` a reply spends at no cost, and the penalty at the cap itself; between them it is linear.
LENGTH_FREE_SHARE = 0.75
LENGTH_PENALTY = 0.25


def length_penalty(tokens: int, max_tokens: int) -> float:
    """``LENGTH_PENALTY`` times how far ``tokens`` runs into the last ``1 - LENGTH_FREE_SHARE`` of ``max_tokens``."""
    free = LENGTH_FREE_SHARE * max_tokens
    return LENGTH_PENALTY * min(max(tokens - free, 0.0) / (max_tokens - free), 1.0)


def constraint_share(task: dict, reply: str) -> float:
    """The share of the task's constraints ``reply`` meets; an empty reply meets none."""
    if not reply.strip():
        return 0.0
    passed = follows_all(task["instruction_ids"], task["kwargs"], reply, task["prompt"])
    return sum(passed) / len(passed)


def reply_reward(task: dict, choice: dict, tokens: int, max_tokens: int) -> float:
    """The reward of one sampled ``choice`` (a Chat Completions choice) of ``tokens`` completion tokens: a reply the
    cap cut meets no constraint, since the general suite scores what it holds then, usually no answer at all."""
    cut = choice.get("finish_reason") == "length"
    share = 0.0 if cut else constraint_share(task, choice["message"].get("content") or "")
    return share - length_penalty(tokens, max_tokens)


def _completion(choice: dict) -> dict:
    message = choice["message"]
    return offline_message(
        {
            "role": "assistant",
            "content": message.get("content"),
            "reasoning_content": message.get("reasoning_content") or message.get("reasoning"),
        }
    )


def sample_instruction_groups(
    tasks: list[dict], config: EndpointConfig, generations: int, seed: int, workers: int = 64
) -> tuple[list[dict], list[dict]]:
    """``(rows, samples)``: one row per task whose replies all came back (prompt, completions, rewards, ``tools`` as
    an empty JSON list, as the assistant rows carry theirs), and per reply a record of its reward, finish reason and
    token count. A request the endpoint refused after every retry drops its task's row."""
    client = ChatClient(config)

    def ask(task_index: int, draw: int) -> dict:
        messages = [{"role": "user", "content": tasks[task_index]["prompt"]}]
        try:
            body, _ = client.complete(messages, [], request_seed(seed, task_index, draw))
        except EndpointError as error:
            return {"error": str(error)}
        return body

    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {
            (task_index, draw): pool.submit(ask, task_index, draw)
            for task_index in range(len(tasks))
            for draw in range(generations)
        }
        bodies = {key: job.result() for key, job in jobs.items()}
    rows, samples = [], []
    for task_index, task in enumerate(tasks):
        replies = [bodies[(task_index, draw)] for draw in range(generations)]
        if any("error" in body for body in replies):
            logger.warning("task %s dropped: %s", task["id"], next(b["error"] for b in replies if "error" in b))
            continue
        completions, rewards = [], []
        for draw, body in enumerate(replies):
            choice, tokens = body["choices"][0], body["usage"]["completion_tokens"]
            reward = reply_reward(task, choice, tokens, config.max_tokens)
            completions.append([_completion(choice)])
            rewards.append(reward)
            samples.append(
                {
                    "task_id": task["id"],
                    "draw": draw,
                    "reward": reward,
                    "finish_reason": choice.get("finish_reason"),
                    "completion_tokens": tokens,
                }
            )
        rows.append(
            {
                "prompt": [offline_message({"role": "user", "content": task["prompt"]})],
                "completions": completions,
                "rewards": rewards,
                "tools": "[]",
                "reasoning_effort": config.reasoning_effort,
                "task_id": task["id"],
                "kind": task["kind"],
                "turn": 0,
            }
        )
    return rows, samples
