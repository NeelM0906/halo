"""The multi-task GRPO mix: tasks of the instruction-following, function-calling and math sources in the
mference_assistant row form (request in ``prompt``, task JSON in ``answer``), each naming its ``source``; the n-gram
overlap check against held-out benchmark prompts; and the weighted mix around the assistant rows."""

from __future__ import annotations

import ast
import hashlib
import json
import random
import re
from typing import Any

from mference_assistant.tasks.generator import rl_row
from mference_assistant.verifiers.function_call import argument_values
from mference_assistant.verifiers.instruction_following import SUPPORTED_INSTRUCTIONS, is_verifiable
from mference_assistant.verifiers.math_answer import CLOSING_FORMATS

ASSISTANT = "mference"
INSTRUCTION_FOLLOWING = "instruction_following"
FUNCTION_CALL = "function_call"
MATH = "math"
SOURCES = (ASSISTANT, INSTRUCTION_FOLLOWING, FUNCTION_CALL, MATH)
DEFAULT_WEIGHTS = {ASSISTANT: 0.6, INSTRUCTION_FOLLOWING: 0.2, FUNCTION_CALL: 0.1, MATH: 0.1}
# Shared word 13-grams are the usual contamination test; a prompt too short for one counts as overlapping when its
# words appear in order inside a reference.
OVERLAP_NGRAM = 13
_WORD = re.compile(r"[a-z0-9]+")


def task_source(task: dict) -> str:
    """The source a task names; an assistant task built before the mix names none."""
    return task.get("source", ASSISTANT)


def _task_id(prefix: str, *parts: str) -> str:
    return f"{prefix}-{hashlib.sha256(chr(0).join(parts).encode()).hexdigest()[:16]}"


def _json(value: Any) -> Any:
    """A JSON-typed dataset cell, which arrives as its text or already parsed."""
    return json.loads(value) if isinstance(value, str) else value


def instruction_following_task(row: dict) -> dict | None:
    """The task of an ``allenai/IF_multi_constraints_upto5`` row, or ``None`` when it is not one user turn or holds a
    constraint the verifier cannot check."""
    messages = list(row["messages"])
    if len(messages) != 1 or messages[0]["role"] != "user":
        return None
    (truth,) = ast.literal_eval(row["ground_truth"])
    ids, kwargs = list(truth["instruction_id"]), list(truth["kwargs"])
    if len(ids) != len(kwargs) or not all(
        name in SUPPORTED_INSTRUCTIONS and is_verifiable(name, args) for name, args in zip(ids, kwargs, strict=True)
    ):
        return None
    prompt = messages[0]["content"]
    return {
        "id": _task_id("if", row["key"], prompt),
        "source": INSTRUCTION_FOLLOWING,
        "family": "if_multi_constraints",
        "kind": INSTRUCTION_FOLLOWING,
        "prompt": prompt,
        "instruction_ids": ids,
        "kwargs": kwargs,
        "constraints": [text for text in row["constraint"].split("\t") if text],
    }


def request_without_constraints(task: dict) -> str:
    """An instruction-following prompt with its constraint sentences removed: the overlap test reads the request,
    since the constraint wordings are shared with IFEval by construction."""
    request = task["prompt"]
    for constraint in task["constraints"]:
        request = request.replace(constraint, " ")
    return request


def math_task(row: dict) -> dict | None:
    """The task of an ``open-r1/DAPO-Math-17k-Processed`` row, or ``None`` when its answer is not an integer."""
    expected = row["reward_model"]["ground_truth"].strip()
    if not re.fullmatch(r"-?\d+", expected):
        return None
    (message,) = row["source_prompt"]
    return {
        "id": _task_id("math", row["extra_info"]["index"]),
        "source": MATH,
        "family": "dapo_math",
        "kind": MATH,
        "prompt": message["content"],
        "question": row["prompt"],
        "expected": expected,
    }


def with_closing_formats(tasks: list[dict], share: float, seed: str) -> list[dict]:
    """``tasks`` with a seeded ``share`` of them asking for one of ``CLOSING_FORMATS`` in turn: the bare problem ends
    with the format's instruction, and the row is graded on its last line in that format."""
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"closing share {share} must lie in [0, 1]")
    chosen = sorted(random.Random(f"{seed}-closing").sample(range(len(tasks)), round(share * len(tasks))))
    names = sorted(CLOSING_FORMATS)
    closed = {}
    for turn, index in enumerate(chosen):
        task, name = tasks[index], names[turn % len(names)]
        instruction = CLOSING_FORMATS[name][0]
        closed[index] = {
            **task,
            "family": f"dapo_math_{name}",
            "prompt": f"{task['question']}\n\n{instruction}",
            "closing": name,
        }
    return [closed.get(index, task) for index, task in enumerate(tasks)]


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content or [])


def conversation_messages(items: list[dict]) -> tuple[str, list[dict]] | None:
    """``(system text, chat messages)`` of an OpenAI Responses input: reasoning items dropped, each call joined to the
    assistant turn it follows, each output answered as a tool turn; ``None`` on an item it cannot place."""
    system, messages, names = [], [], {}
    for item in items:
        kind = item.get("type", "message")
        if kind == "reasoning":
            continue
        if kind == "function_call":
            call = {
                "id": item["call_id"],
                "type": "function",
                "function": {"name": item["name"], "arguments": item["arguments"]},
            }
            names[item["call_id"]] = item["name"]
            if messages and messages[-1]["role"] == "assistant":
                messages[-1].setdefault("tool_calls", []).append(call)
            else:
                messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        elif kind == "function_call_output":
            if item["call_id"] not in names:
                return None
            name = names[item["call_id"]]
            messages.append({"role": "tool", "tool_call_id": item["call_id"], "name": name, "content": item["output"]})
        elif kind == "message" and item.get("role") == "system":
            system.append(_text(item.get("content")))
        elif kind == "message" and item.get("role") in ("user", "assistant"):
            messages.append({"role": item["role"], "content": _text(item.get("content"))})
        else:
            return None
    return "\n\n".join(text for text in system if text.strip()), messages


def function_call_task(row: dict, max_chars: int) -> dict | None:
    """The task of a ``nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1`` row whose next action is a call, or
    ``None`` for a reply action, an unplaceable history, a call to an unlisted function or a prompt over
    ``max_chars``."""
    expected = _json(row["expected_action"])
    if expected.get("type") != "function_call" or argument_values(expected.get("arguments")) is None:
        return None
    params = row["responses_create_params"]
    conversation = conversation_messages([_json(item) for item in params["input"]])
    if conversation is None or not conversation[1] or conversation[1][-1]["role"] not in ("user", "tool"):
        return None
    system, messages = conversation
    tools = [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description") or "",
                "parameters": _json(tool["parameters"]),
            },
        }
        for tool in params["tools"]
    ]
    if expected["name"] not in {tool["function"]["name"] for tool in tools}:
        return None
    if len(system) + len(json.dumps(messages)) + len(json.dumps(tools)) > max_chars:
        return None
    request = next((message["content"] for message in reversed(messages) if message["role"] == "user"), "")
    info = row["info"]
    return {
        "id": _task_id("fc", str(row["trajectory_id"]), str(info["turn"]), str(info["step"]), str(info["depth"])),
        "source": FUNCTION_CALL,
        "family": "nemotron_pivot",
        "kind": FUNCTION_CALL,
        "prompt": request,
        "system": system,
        "messages": messages,
        "tools": tools,
        "expected": {"name": expected["name"], "arguments": expected["arguments"]},
    }


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[index : index + n]) for index in range(len(words) - n + 1)}


def overlapping(texts: list[str], references: list[str], n: int = OVERLAP_NGRAM) -> list[int]:
    """Indices of ``texts`` sharing a word ``n``-gram with any reference, or, when shorter than ``n`` words, found
    whole inside one."""
    grams: set[tuple[str, ...]] = set()
    joined = []
    for reference in references:
        words = _words(reference)
        grams |= _ngrams(words, n)
        joined.append(f" {' '.join(words)} ")
    hits = []
    for index, text in enumerate(texts):
        words = _words(text)
        if len(words) >= n:
            hit = not grams.isdisjoint(_ngrams(words, n))
        else:
            hit = bool(words) and any(f" {' '.join(words)} " in reference for reference in joined)
        if hit:
            hits.append(index)
    return hits


def multitask_row(task: dict) -> dict:
    """A GRPO row of any source: ``rl_row``'s columns plus ``source``, so one file loads with one schema."""
    if task_source(task) == ASSISTANT:
        return {**rl_row(task), "source": ASSISTANT}
    return {
        "id": task["id"],
        "prompt": task["prompt"],
        "answer": json.dumps(task, ensure_ascii=False),
        "family": task["family"],
        "kind": task["kind"],
        "surfaces": [],
        "source": task["source"],
    }


def mix_counts(assistant_rows: int, weights: dict[str, float]) -> dict[str, int]:
    """Rows per source: every assistant row, and each other source in proportion to it by ``weights``."""
    if set(weights) != set(SOURCES) or weights[ASSISTANT] <= 0 or min(weights.values()) < 0:
        raise ValueError(f"weights {weights} must give each of {SOURCES} a share, the assistant's above 0")
    unit = assistant_rows / weights[ASSISTANT]
    return {source: assistant_rows if source == ASSISTANT else round(unit * weights[source]) for source in SOURCES}


def build_mix(tasks: dict[str, list[dict]], weights: dict[str, float], seed: str) -> list[dict]:
    """Every assistant task with ``mix_counts`` of each other source sampled without replacement, shuffled; raises
    when a source holds fewer tasks than its share."""
    counts = mix_counts(len(tasks[ASSISTANT]), weights)
    rng = random.Random(seed)
    mixed = list(tasks[ASSISTANT])
    for source in SOURCES[1:]:
        pool = tasks[source]
        if counts[source] > len(pool):
            raise ValueError(f"{source}: the mix takes {counts[source]} tasks, the source holds {len(pool)}")
        mixed += rng.sample(pool, counts[source])
    rng.shuffle(mixed)
    return mixed
