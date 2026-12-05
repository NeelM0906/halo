"""Replaying a task's oracle plan through the toolset: the reference transcript (OpenAI format) that solves it, used
for SFT data, for the tests that pin every task to a full score, and by the mock server in the evaluator's tests."""

from __future__ import annotations

import json
import re

from mference_assistant.catalog import episode_system_prompt
from mference_assistant.tools import Toolset
from mference_assistant.world import build_episode_world

_CITE = re.compile(r"\{cite:([^}]+)\}")


def opening_messages(task: dict, world: dict, toolset: Toolset) -> list[dict]:
    """The system and user turns every episode of ``task`` starts with."""
    return [
        {"role": "system", "content": episode_system_prompt(task, world, toolset)},
        {"role": "user", "content": task["prompt"]},
    ]


def resolve_answer(template: str, world: dict) -> str:
    """Fills ``{cite:<source>}`` with the number the source got in this episode; raises if it never appeared."""
    numbers = world["session"]["citations"]

    def number(match: re.Match) -> str:
        key = match.group(1)
        if key not in numbers:
            raise KeyError(f"oracle answer cites {key}, which no tool call surfaced")
        return f"[{numbers[key]}]"

    return _CITE.sub(number, template)


def solve(task: dict, toolset: Toolset, arguments_as_text: bool = True) -> tuple[list[dict], dict]:
    """``(messages, final world)`` of the oracle plan. Raises when an oracle call errors, since a plan that needs an
    error to finish is a broken task. ``arguments_as_text`` writes call arguments as JSON text (the OpenAI wire form)
    rather than mappings (the form Qwen3.5's chat template renders)."""
    world = build_episode_world(task["world"])
    messages = opening_messages(task, world, toolset)
    for turn, step in enumerate(task["oracle"]["steps"]):
        step = [{**call, "arguments": toolset.ordered_arguments(call["name"], call["arguments"])} for call in step]
        calls = [
            {
                "id": f"call_{turn}_{index}",
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": json.dumps(call["arguments"], ensure_ascii=False)
                    if arguments_as_text
                    else call["arguments"],
                },
            }
            for index, call in enumerate(step)
        ]
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        for call, wire in zip(step, calls, strict=True):
            result = toolset.execute(world, call["name"], call["arguments"])
            if result.startswith("Error:"):
                raise ValueError(f"task {task.get('id')}: oracle call {call['name']} failed: {result}")
            messages.append({"role": "tool", "tool_call_id": wire["id"], "name": call["name"], "content": result})
    messages.append({"role": "assistant", "content": resolve_answer(task["oracle"]["answer"], world)})
    return messages, world
