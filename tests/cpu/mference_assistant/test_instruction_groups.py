#!/usr/bin/env python
"""Instruction-following offline GRPO groups: a reply earns the share of its constraints met, a reply the token cap
cut earns none, the length penalty runs only over the cap's last quarter, and a group is written only when every reply
came back, in the row form the assistant groups use."""

import json

import pytest

from mference_assistant.evaluation import ChatClient, EndpointConfig, EndpointError
from mference_assistant.instruction_groups import (
    LENGTH_FREE_SHARE,
    LENGTH_PENALTY,
    length_penalty,
    reply_reward,
    sample_instruction_groups,
)

TASK = {
    "id": "if-lower",
    "kind": "instruction_following",
    "prompt": "Describe the sea in two sentences, all in lowercase, and mention the tide.",
    "instruction_ids": ["change_case:english_lowercase", "keywords:existence"],
    "kwargs": [{}, {"keywords": ["tide"]}],
}
BOTH = "the sea is wide. the tide moves all day."
ONE = "The sea is wide. The tide moves all day."


def _choice(content, finish_reason="stop", reasoning="think"):
    return {"message": {"content": content, "reasoning_content": reasoning}, "finish_reason": finish_reason}


def test_the_length_penalty_spares_the_first_three_quarters_and_reaches_its_full_cost_at_the_cap():
    free = int(LENGTH_FREE_SHARE * 4096)
    assert length_penalty(0, 4096) == length_penalty(free, 4096) == 0.0
    assert 0.0 < length_penalty(free + 1, 4096) < length_penalty(free + 512, 4096) < LENGTH_PENALTY
    assert length_penalty(4096, 4096) == length_penalty(9000, 4096) == LENGTH_PENALTY


def test_a_reply_earns_the_share_of_constraints_it_meets():
    assert reply_reward(TASK, _choice(BOTH), 400, 4096) == 1.0
    assert reply_reward(TASK, _choice(ONE), 400, 4096) == 0.5
    assert reply_reward(TASK, _choice(""), 400, 4096) == 0.0


def test_a_reply_the_cap_cut_meets_nothing_and_pays_the_full_length_cost():
    # Even text that would pass scores nothing once the cap cut it: the general suite reads it cut.
    assert reply_reward(TASK, _choice(BOTH, finish_reason="length"), 4096, 4096) == -LENGTH_PENALTY
    assert reply_reward(TASK, _choice(None, finish_reason="length", reasoning="x" * 9000), 4096, 4096) < 0


def test_a_long_correct_reply_ranks_below_a_short_one_and_above_a_wrong_one():
    short, long = reply_reward(TASK, _choice(BOTH), 900, 4096), reply_reward(TASK, _choice(BOTH), 3900, 4096)
    assert short > long > reply_reward(TASK, _choice(ONE), 900, 4096)


@pytest.fixture
def served(monkeypatch):
    """Draw 0 meets both constraints, draw 1 one of them, draw 2 is cut by the cap and draw 3 meets both late; every
    request of the task ``refused`` fails."""
    requests = []

    def complete(self, messages, tools, seed):
        requests.append({"messages": messages, "tools": tools, "seed": seed})
        if messages[0]["content"] == "refused":
            raise EndpointError("503")
        draw = len([r for r in requests if r["messages"] == messages]) - 1
        choice, tokens = [
            (_choice(BOTH), 300),
            (_choice(ONE), 300),
            (_choice(None, "length", "x" * 100), 4096),
            (_choice(BOTH), 3900),
        ][draw]
        return {"choices": [choice], "usage": {"completion_tokens": tokens}}, 0.1

    monkeypatch.setattr(ChatClient, "complete", complete)
    return requests


def test_a_group_holds_every_reply_with_its_reward_in_the_assistant_row_form(served):
    refused = {**TASK, "id": "if-refused", "prompt": "refused"}
    config = EndpointConfig(base_url="http://unused/v1", model="tuned", max_tokens=4096)
    rows, samples = sample_instruction_groups([TASK, refused], config, generations=4, seed=7, workers=1)

    assert [row["task_id"] for row in rows] == ["if-lower"], "a task with a refused request writes no row"
    (row,) = rows
    assert row["prompt"][0]["role"] == "user" and row["prompt"][0]["content"] == TASK["prompt"]
    assert json.loads(row["tools"]) == [] and row["turn"] == 0
    assert row["rewards"][:3] == [1.0, 0.5, -LENGTH_PENALTY]
    assert 1.0 - LENGTH_PENALTY < row["rewards"][3] < 1.0
    cut = row["completions"][2][0]
    assert cut["role"] == "assistant" and cut["content"] == "" and cut["reasoning_content"] == "x" * 100
    assert set(row["completions"][0][0]) == set(row["prompt"][0]), "every message carries the same keys"
    assert [sample["finish_reason"] for sample in samples] == ["stop", "stop", "length", "stop"]
    assert all(request["tools"] == [] for request in served), "the request offers no tool, as the general suite"
    assert len({request["seed"] for request in served if request["messages"][0]["content"] != "refused"}) == 4
