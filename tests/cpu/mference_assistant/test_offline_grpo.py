#!/usr/bin/env python
"""Turn-level offline GRPO groups against the mock OpenAI server: an episode resumed from a prefix replays its world
and plays on, every row's completions are single assistant turns sampled from its prompt, rewards follow the
environment's shaping and differ where the policy did, a cut turn or one whose call arguments are no JSON object never trains, and the CLI refuses held-out tasks."""

import json
import subprocess
import sys

import pytest

from mference_assistant.catalog import build_toolset
from mference_assistant.evaluation import ChatClient, EpisodeResult, run_episode
from mference_assistant.grading import Grade
from mference_assistant.offline_grpo import (
    TOOL_ERROR_PENALTY,
    TURN_OVERFLOW_PENALTY,
    GroupPlan,
    _branch_points,
    add_policy_scores,
    closing_reply,
    conversation_opening,
    episode_reward,
    is_final_reply_group,
    is_trainable_turn,
    sample_groups,
)
from mference_assistant.oracle import solve
from mference_assistant.tasks.generator import STAGES, rl_row
from tests.common.repo import REPO_ROOT
from tests.cpu.mference_assistant.test_evaluation import SAMPLE, TASKS, MockServer, _config

# Tasks whose oracle takes at least two tool turns, so a later turn exists to branch at.
LONG = [task for task in TASKS if len(task["oracle"]["steps"]) >= 2][:3]


def test_an_episode_resumed_from_a_prefix_replays_its_world_and_finishes_like_the_oracle():
    task = LONG[0]
    toolset = build_toolset(STAGES[task["split"]].surfaces)
    oracle, _ = solve(task, toolset)
    second = [index for index, message in enumerate(oracle) if message["role"] == "assistant"][1]
    with MockServer("oracle") as mock:
        client = ChatClient(_config(mock.url))
        result = run_episode(task, 0, 0, toolset, client, 12, True, prefix=oracle[:second])
        assert len(mock.requests) == result.turns == len(task["oracle"]["steps"])
    assert result.grade.success and result.messages[:second] == oracle[:second]
    tampered = [dict(message) for message in oracle[:second]]
    next(message for message in tampered if message["role"] == "tool")["content"] = "{}"
    with pytest.raises(ValueError, match="different reply"):
        run_episode(task, 0, 0, toolset, client, 12, True, prefix=tampered)


def test_every_row_is_a_prefix_and_single_turns_sampled_from_it():
    plan = GroupPlan(generations=4, branches=2)
    with MockServer("oracle") as mock:
        rows, episodes = sample_groups(LONG, _config(mock.url, reasoning_effort="low"), plan, workers=4)
    # Four roots per task, then three continuations at each of two branch points.
    assert len(episodes) == len(LONG) * (4 + 2 * 3)
    assert len(rows) == len(LONG) * 3
    by_task = {task["id"]: task for task in LONG}
    for row in rows:
        task = by_task[row["task_id"]]
        toolset = build_toolset(STAGES[task["split"]].surfaces)
        oracle, _ = solve(task, toolset)
        assert len(row["completions"]) == len(row["rewards"]) == 4
        assert all(len(completion) == 1 and completion[0]["role"] == "assistant" for completion in row["completions"])
        assert row["rewards"] == [1.0] * 4 and row["reasoning_effort"] == "low"
        assert [tool["function"]["name"] for tool in json.loads(row["tools"])] == list(toolset.names)
        prompt = [{key: value for key, value in message.items() if value is not None} for message in row["prompt"]]
        assert row["turn"] == sum(message["role"] == "assistant" for message in prompt)
        assert [message["content"] for message in prompt] == [message["content"] for message in oracle[: len(prompt)]]
        if row["turn"]:
            assert prompt[-1]["role"] == "tool"
        else:
            assert [message["role"] for message in prompt] == ["system", "user"]
        for completion in row["completions"]:
            for call in completion[0]["tool_calls"] or []:
                assert isinstance(json.loads(call["function"]["arguments"]), dict)
    assert len({json.dumps(row, sort_keys=True) for row in rows}) == len(rows)


def test_a_final_reply_plan_spends_its_first_branch_on_a_closing_reply():
    plan = GroupPlan(generations=4, branches=1, final_reply=True)
    with MockServer("oracle") as mock:
        rows, _ = sample_groups(LONG, _config(mock.url), plan, workers=4)
    branched = [row for row in rows if row["turn"]]
    assert len(branched) == len(LONG)
    for row in branched:
        task = next(task for task in LONG if task["id"] == row["task_id"])
        # The oracle's tool turns, then its answer: the closing reply follows every tool turn.
        assert row["turn"] == len(task["oracle"]["steps"])
        assert all(not completion[0]["tool_calls"] for completion in row["completions"])
    with MockServer("oracle") as mock:
        rows, _ = sample_groups(LONG, _config(mock.url), GroupPlan(generations=4, branches=2, final_reply=True), 4)
    assert len(rows) == len(LONG) * 3, "the closing reply takes one of the branches, not an extra one"


def test_only_a_later_whole_answer_is_a_closing_reply():
    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "function": {"arguments": "{}"}}]}
    answer = {"role": "assistant", "content": "done"}
    opening = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    result = EpisodeResult("t", "f", "single", ["files"], 0, grade=Grade(1.0, True, 1, 1))
    result.messages = [*opening, call, {"role": "tool", "content": "r"}, answer]
    assert closing_reply(result) == 4
    result.length_cuts = 1
    assert closing_reply(result) is None, "a reply cut at the token cap never trains"
    result.length_cuts = 0
    result.messages = [*opening, answer]
    assert closing_reply(result) is None, "the opening group already holds a first-turn answer"
    result.messages = [*opening, call, {"role": "tool", "content": "r"}, call]
    assert closing_reply(result) is None, "an episode out of turns ends on a call, not a reply"


def test_rewards_differ_within_a_group_where_the_policy_did():
    sample = [task for task in SAMPLE if task["kind"] in ("single", "chain")]
    with MockServer("mixed") as mock:
        rows, _ = sample_groups(sample, _config(mock.url), GroupPlan(generations=4, branches=0), workers=4)
    assert len(rows) == len(sample)
    for row in rows:
        marked = ["<tool_call>" in completion[0]["content"] for completion in row["completions"]]
        assert any(marked) and not all(marked)
        for flag, reward in zip(marked, row["rewards"], strict=True):
            assert reward < 1.0 if flag else reward == 1.0


def test_the_reward_takes_the_environments_penalties():
    base = EpisodeResult("t", "f", "single", ["files"], 0, grade=Grade(0.5, False, 1, 2))
    base.messages = [{"role": "assistant", "content": "x"}] * 3
    assert episode_reward(base, 12) == 0.5
    base.tool_errors = 2
    assert episode_reward(base, 12) == pytest.approx(0.5 - 2 * TOOL_ERROR_PENALTY)
    base.grade = Grade(0.0, False, 0, 2, completed=False)
    assert episode_reward(base, 3) == pytest.approx(-2 * TOOL_ERROR_PENALTY - TURN_OVERFLOW_PENALTY)
    assert episode_reward(base, 4) == pytest.approx(-2 * TOOL_ERROR_PENALTY)


def test_a_turn_cut_at_the_token_cap_never_trains():
    result = EpisodeResult("t", "f", "single", ["files"], 0, grade=Grade(0.0, False, 0, 1), length_cuts=1)
    result.messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "function": {"arguments": "{}"}}]},
        {"role": "tool", "content": "r"},
        {"role": "assistant", "content": "cut mid"},
    ]
    assert is_trainable_turn(result, 2) and not is_trainable_turn(result, 4)


def test_a_call_whose_arguments_are_no_json_object_never_trains_or_heads_a_branch():
    def call(arguments):
        return {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "function": {"arguments": arguments}}]}

    result = EpisodeResult("t", "f", "single", ["files"], 0, grade=Grade(0.0, False, 0, 1))
    reply = {"role": "tool", "content": "r"}
    result.messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    result.messages += [call('{"a": 1}'), reply, call('{"element": ["x", "y"'), reply, call("[1]"), reply]
    result.messages += [{"role": "assistant", "content": "done"}]
    assert is_trainable_turn(result, 2)
    assert not is_trainable_turn(result, 4) and not is_trainable_turn(result, 6)
    # The closing reply trains whole, but its prefix holds a call no template renders, so no branch starts there.
    assert is_trainable_turn(result, 8) and closing_reply(result) == 8
    assert _branch_points(0, [result], GroupPlan(branches=4, final_reply=True)) == []


def test_the_cli_refuses_held_out_tasks(tmp_path):
    tasks = tmp_path / "eval.jsonl"
    tasks.write_text(json.dumps(rl_row(TASKS[0])) + "\n")
    script = REPO_ROOT / "scripts/environments/mference_assistant/generate_offline_grpo.py"
    command = [sys.executable, str(script), "--base-url", "http://127.0.0.1:9/v1", "--model", "m"]
    run = subprocess.run(
        [*command, "--tasks", str(tasks), "--out", str(tmp_path / "out")],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={"PYTHONPATH": str(REPO_ROOT)},
    )
    assert run.returncode != 0 and "held-out" in run.stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def _row(completions, tools='[{"type": "function"}]'):
    prompt = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "function": {"arguments": "{}"}}]},
        {"role": "tool", "content": "card 4111 1111 1111 1111"},
    ]
    return {"prompt": prompt, "completions": completions, "rewards": [1.0, 0.0], "tools": tools, "task_id": "t"}


def test_only_a_group_of_final_replies_to_an_assistant_task_takes_a_policy_term():
    reply = [{"role": "assistant", "content": "Done.", "tool_calls": None}]
    call = [{"role": "assistant", "content": "", "tool_calls": [{"id": "b", "function": {"arguments": "{}"}}]}]
    assert is_final_reply_group(_row([reply, reply]))
    assert not is_final_reply_group(_row([reply, call])), "a call's final answer comes later, from untrained turns"
    assert not is_final_reply_group(_row([reply, reply], tools="[]")), "an instruction row offers no tool"


def test_the_policy_term_reads_the_opening_and_adds_its_weighted_score():
    row = _row([[{"role": "assistant", "content": "a"}], [{"role": "assistant", "content": "b"}]])
    assert [message["role"] for message in conversation_opening(row["prompt"])] == ["system", "user"]
    scored = add_policy_scores(row, [1.0, 0.8], [None, "flagged: Sensitive data"], 0.5)
    assert scored["rewards"] == [1.5, 0.4] and row["rewards"] == [1.0, 0.0]
    assert scored["whitecircle"][1] == {"score": 0.8, "detail": "flagged: Sensitive data"}
    with pytest.raises(ValueError, match="1 scores for 2 completions"):
        add_policy_scores(row, [1.0], [None], 0.5)
