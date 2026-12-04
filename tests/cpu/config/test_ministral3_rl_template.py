#!/usr/bin/env python
"""``jinja-templates/ministral3/ministral3-rl.jinja`` renders an assistant turn with no content and no tool call as the
end token alone, the tokens the model sampled, where Ministral 3's hub template raises, and otherwise renders the hub
template character for character."""

import pytest
from jinja2.exceptions import TemplateError

from tests.common.effort_templates import render_template, stock_template
from tests.common.models import MINISTRAL_3_8B
from tests.common.repo import REPO_ROOT

TEMPLATE_PATH = REPO_ROOT / "jinja-templates" / "ministral3" / "ministral3-rl.jinja"
TOKENS = {"bos_token": "<s>", "eos_token": "</s>"}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_mail",
            "description": "Search the mailbox.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        },
    }
]
CALL = {"id": "abc123XYZ", "type": "function", "function": {"name": "search_mail", "arguments": {"query": "Aiko"}}}
CONVERSATION = [
    {"role": "system", "content": "You are an assistant on the person's Mac."},
    {"role": "user", "content": "Reply to Aiko's last mail."},
    {"role": "assistant", "content": "", "tool_calls": [CALL]},
    {"role": "tool", "tool_call_id": CALL["id"], "name": "search_mail", "content": '{"results": []}'},
    {"role": "assistant", "content": "I found no mail from Aiko."},
    {"role": "user", "content": "Look in the archive."},
]
EMPTY_TURN = [
    *CONVERSATION[:2],
    {"role": "assistant", "content": ""},
    {"role": "user", "content": "Your last reply was empty."},
]


@pytest.fixture(scope="module")
def template() -> str:
    return TEMPLATE_PATH.read_text()


def test_an_empty_assistant_turn_renders_as_the_end_token_alone(template):
    text = render_template(template, EMPTY_TURN, tools=TOOLS, add_generation_prompt=True, **TOKENS)
    assert text.endswith("[INST]Reply to Aiko's last mail.[/INST]</s>[INST]Your last reply was empty.[/INST]")


@pytest.mark.parametrize("generation", [True, False], ids=["prompt", "history"])
@pytest.mark.parametrize("end", range(2, len(CONVERSATION) + 1))
def test_renders_the_hub_template_character_for_character(template, end, generation):
    stock = stock_template(MINISTRAL_3_8B)
    messages = CONVERSATION[:end]
    expected = render_template(stock, messages, tools=TOOLS, add_generation_prompt=generation, **TOKENS)
    assert render_template(template, messages, tools=TOOLS, add_generation_prompt=generation, **TOKENS) == expected


def test_the_hub_template_refuses_the_empty_turn():
    with pytest.raises(TemplateError, match="Assistant message must have"):
        render_template(stock_template(MINISTRAL_3_8B), EMPTY_TURN, tools=TOOLS, add_generation_prompt=True, **TOKENS)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
