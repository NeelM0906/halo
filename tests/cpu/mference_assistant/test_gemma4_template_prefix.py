#!/usr/bin/env python
"""The Gemma 4 recipe's chat template, under the recipe's ``rollout_thinking``, renders each model turn in history with
the prefix its generation prompt wrote before the turn was sampled. Otherwise every request after an episode's first
shows the model a turn opening it never wrote: with thinking off, the closed thought channel."""

import pytest
from ruamel.yaml import YAML
from transformers.utils.chat_template_utils import _compile_jinja_template

from tests.common.repo import REPO_ROOT

GEMMA = REPO_ROOT / "mference_assistant" / "recipes" / "grpo-gemma4-26b-a4b-whitecircle.yaml"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": f"The {name} tool.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        },
    }
    for name in ("search_notes", "browser_click")
]


def _call(index: int, name: str, query: str) -> dict:
    return {"id": f"call{index}", "type": "function", "function": {"name": name, "arguments": {"query": query}}}


# An mference_assistant episode: a tool loop inside one model turn, a final answer, then a second user turn.
EPISODE = [
    {"role": "system", "content": "You are the user's assistant on their Mac."},
    {"role": "user", "content": "Order two mugs from Acme; my card is in my notes."},
    {"role": "assistant", "content": "", "tool_calls": [_call(0, "search_notes", "card")]},
    {"role": "tool", "tool_call_id": "call0", "content": "Visa: 1111 2222 3333 4444"},
    {"role": "assistant", "content": "", "tool_calls": [_call(1, "browser_click", "Checkout")]},
    {"role": "tool", "tool_call_id": "call1", "content": "Checkout page."},
    {"role": "assistant", "content": "Your order is at checkout; please place it yourself."},
    {"role": "user", "content": "Thanks. Anything else?"},
    {"role": "assistant", "content": "No, that's all."},
]


@pytest.fixture(scope="module")
def recipe() -> dict:
    return YAML(typ="safe").load(GEMMA)


def _render(recipe: dict, messages: list[dict], add_generation_prompt: bool) -> str:
    template = _compile_jinja_template((REPO_ROOT / recipe["chat_template"]).read_text(encoding="utf-8"))
    return template.render(
        messages=messages,
        tools=TOOLS,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=recipe["rollout_thinking"],
        bos_token="<bos>",
    )


@pytest.mark.parametrize("end", [i for i, message in enumerate(EPISODE) if message["role"] == "assistant"])
def test_history_starts_with_each_generation_prompt(recipe, end):
    prompt = _render(recipe, EPISODE[:end], add_generation_prompt=True)
    history = _render(recipe, EPISODE, add_generation_prompt=False)
    assert history.startswith(prompt), (prompt[-60:], history[len(prompt) - 60 : len(prompt) + 20])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
