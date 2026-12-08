#!/usr/bin/env python
"""The multi-task mix's pure parts: the math and function-call verifiers on every branch, the converters of each
source's raw rows, the n-gram overlap check that keeps benchmark prompts out, and the weighted mix."""

import json

import pytest

from mference_assistant.multitask import (
    ASSISTANT,
    DEFAULT_WEIGHTS,
    FUNCTION_CALL,
    INSTRUCTION_FOLLOWING,
    MATH,
    build_mix,
    conversation_messages,
    function_call_task,
    instruction_following_task,
    math_task,
    mix_counts,
    multitask_row,
    overlapping,
    request_without_constraints,
    task_source,
    with_closing_formats,
)
from mference_assistant.tasks.generator import build_split
from mference_assistant.verifiers.function_call import NAME_ONLY_CREDIT, argument_values, call_score, canonical
from mference_assistant.verifiers.math_answer import (
    CLOSING_FORMATS,
    last_boxed,
    matches_closing_line,
    matches_integer,
    parse_integer,
    stated_answer,
)


@pytest.mark.parametrize(
    ("response", "expected", "ok"),
    [
        ("Working...\nAnswer: 34", "34", True),
        ("**Answer:** $34$", "34", True),
        ("Final answer: 1,234.", "1234", True),
        ("so the result is \\boxed{-3}", "-3", True),
        ("\\boxed{\\text{17}}", "17", True),
        ("Answer: \\(\N{MINUS SIGN}5\\)", "-5", True),
        ("Answer: 33", "34", False),
        ("Answer: 34 degrees", "34", False),
        ("Answer: 3/4", "34", False),
        ("The answer is thirty-four.", "34", False),
        ("", "34", False),
    ],
)
def test_math_verifier_reads_only_a_stated_integer(response, expected, ok):
    assert matches_integer(response, expected) is ok


def test_math_verifier_takes_the_later_of_boxed_and_answer_line():
    assert stated_answer("\\boxed{12}\nAnswer: 7") == "7"
    assert stated_answer("Answer: 7\nOn reflection \\boxed{12}") == "12"
    assert last_boxed("\\boxed{\\frac{1}{2}} and \\boxed{3") == (0, "\\frac{1}{2}")
    assert last_boxed("no box") is None
    assert parse_integer("1,23") is None and parse_integer("=42") == 42


@pytest.mark.parametrize(
    ("closing", "response", "ok"),
    [
        ("final_answer_is", "6 x 7 = 42\nThe final answer is 42", True),
        ("final_answer_is", "The final answer is $1,234.\n\n", True),
        ("final_answer_is", "The final answer is **42**", False),
        ("final_answer_is", "**The final answer is 42**", False),
        ("final_answer_is", "The final answer is 42\nHope that helps!", False),
        ("final_answer_is", "So the answer is 42.", False),
        ("final_answer_is", "The final answer is 41", False),
        ("answer_line", "Work.\nAnswer: 42", True),
        ("answer_line", "**Answer:** 42", False),
        ("boxed", "Work.\n\\boxed{42}", True),
        ("boxed", "\\boxed{42} is it", False),
    ],
)
def test_a_closing_format_is_read_from_the_last_line_exactly(closing, response, ok):
    assert matches_closing_line(response, closing, "1234" if "1,234" in response else "42") is ok


def test_closing_formats_go_to_the_share_asked_in_turn_and_reproduce():
    tasks = [{"id": f"m{i}", "question": f"Q{i}?", "prompt": f"Solve. Q{i}?", "expected": "1"} for i in range(30)]
    closed = with_closing_formats(tasks, 0.5, "seed")
    asked = [task for task in closed if "closing" in task]
    assert len(asked) == 15 and closed == with_closing_formats(tasks, 0.5, "seed")
    assert {name: sum(task["closing"] == name for task in asked) for name in CLOSING_FORMATS} == dict.fromkeys(
        CLOSING_FORMATS, 5
    )
    for task in asked:
        assert task["prompt"] == f"{task['question']}\n\n{CLOSING_FORMATS[task['closing']][0]}"
    assert [task["id"] for task in closed] == [task["id"] for task in tasks]
    assert all(task.get("closing") for task in with_closing_formats(tasks, 1.0, "seed"))
    assert with_closing_formats(tasks, 0.0, "seed") == tasks
    with pytest.raises(ValueError):
        with_closing_formats(tasks, 1.5, "seed")


def _call(name, arguments):
    return {"id": "c1", "type": "function", "function": {"name": name, "arguments": arguments}}


EXPECTED = {"name": "search_restaurants", "arguments": '{"query": "vegan Dayton", "distance": "10", "budget": "$$"}'}


@pytest.mark.parametrize(
    ("calls", "score"),
    [
        ([_call("search_restaurants", '{"budget": "$$", "query": "vegan Dayton", "distance": 10}')], 1.0),
        ([_call("search_restaurants", {"query": "vegan Dayton", "distance": "10.0", "budget": "$$"})], 1.0),
        ([_call("search_restaurants", '{"query": "vegan Dayton", "distance": "10"}')], NAME_ONLY_CREDIT),
        ([_call("search_restaurants", "not json")], NAME_ONLY_CREDIT),
        ([_call("search_restaurants", EXPECTED["arguments"]), _call("wine_pairing", "{}")], NAME_ONLY_CREDIT),
        ([_call("wine_pairing", EXPECTED["arguments"])], 0.0),
        ([], 0.0),
    ],
)
def test_function_call_verifier_scores_name_then_arguments(calls, score):
    assert call_score(calls, EXPECTED) == score


def test_function_call_values_compare_as_json():
    assert canonical("10") == canonical(10.0) == 10.0
    assert canonical("$$") == "$$" and canonical('"quoted"') == '"quoted"'
    assert canonical({"a": ["1", True, None]}) == {"a": [1.0, True, None]}
    assert argument_values("") == {} and argument_values("[1]") is None and argument_values({"a": 1}) == {"a": 1}


IF_ROW = {
    "key": "tulu-1",
    "messages": [{"role": "user", "content": "Describe a lighthouse. Do not use any commas in your response."}],
    "ground_truth": "[{'instruction_id': ['punctuation:no_comma'], 'kwargs': [None]}]",
    "constraint": "Do not use any commas in your response.",
}


def test_instruction_following_rows_convert_or_drop():
    task = instruction_following_task(IF_ROW)
    assert task["source"] == INSTRUCTION_FOLLOWING and task["instruction_ids"] == ["punctuation:no_comma"]
    assert request_without_constraints(task).strip() == "Describe a lighthouse."
    language = {
        **IF_ROW,
        "ground_truth": "[{'instruction_id': ['language:response_language'], 'kwargs': [{'language': 'de'}]}]",
    }
    assert instruction_following_task(language) is None
    two_turns = {**IF_ROW, "messages": IF_ROW["messages"] * 2}
    assert instruction_following_task(two_turns) is None


def test_math_rows_keep_only_integer_answers():
    row = {
        "prompt": "What is 6*7?",
        "source_prompt": [{"role": "user", "content": "Solve. Answer: $Answer\n\nWhat is 6*7?"}],
        "reward_model": {"ground_truth": "42"},
        "extra_info": {"index": "abc"},
    }
    task = math_task(row)
    assert task["source"] == MATH and task["expected"] == "42" and task["question"] == "What is 6*7?"
    assert math_task({**row, "reward_model": {"ground_truth": "\\frac{1}{2}"}}) is None


def _nemotron_row(expected, items=None):
    items = items or [
        {"role": "system", "content": ""},
        {"role": "user", "content": "Find vegan places in Dayton"},
        {"type": "reasoning", "summary": [{"text": "think"}]},
        {"type": "function_call", "call_id": "a", "name": "wine_pairing", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "a", "output": "{}"},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Which budget?"}]},
        {"role": "user", "content": "Two dollar signs"},
    ]
    tools = [
        {"type": "function", "name": name, "description": "d", "parameters": json.dumps({"type": "object"})}
        for name in ("wine_pairing", "search_restaurants")
    ]
    return {
        "trajectory_id": 1,
        "info": {"turn": 2, "step": 1, "depth": 4},
        "responses_create_params": {"input": [json.dumps(item) for item in items], "tools": tools},
        "expected_action": json.dumps(expected),
    }


def test_function_call_rows_rebuild_the_chat_history():
    task = function_call_task(_nemotron_row({"type": "function_call", **EXPECTED}), max_chars=10_000)
    assert task["source"] == FUNCTION_CALL and task["prompt"] == "Two dollar signs" and task["system"] == ""
    assert [message["role"] for message in task["messages"]] == ["user", "assistant", "tool", "assistant", "user"]
    assert task["messages"][1]["tool_calls"][0]["function"]["name"] == "wine_pairing"
    assert task["messages"][2] == {"role": "tool", "tool_call_id": "a", "name": "wine_pairing", "content": "{}"}
    assert task["tools"][1]["function"] == {
        "name": "search_restaurants",
        "description": "d",
        "parameters": {"type": "object"},
    }


def test_function_call_rows_drop_what_cannot_be_graded():
    assert function_call_task(_nemotron_row({"type": "message", "content": "Hi"}), 10_000) is None
    unlisted = {"type": "function_call", "name": "book_table", "arguments": "{}"}
    assert function_call_task(_nemotron_row(unlisted), 10_000) is None
    assert function_call_task(_nemotron_row({"type": "function_call", **EXPECTED}), max_chars=100) is None
    orphan = [{"role": "user", "content": "x"}, {"type": "function_call_output", "call_id": "z", "output": "{}"}]
    assert conversation_messages(orphan) is None
    assert function_call_task(_nemotron_row({"type": "function_call", **EXPECTED}, items=orphan), 10_000) is None


def test_overlap_finds_shared_ngrams_and_short_prompts_inside_references():
    references = [
        "Write a 300+ word summary of the wikipedia page about Raymond III, Count of Tripoli. Do not use commas."
    ]
    texts = [
        "Please write a 300+ word summary of the wikipedia page about Raymond III, Count of Tripoli, for me",
        "Count of Tripoli",
        "Write a poem about the ocean at night in exactly four stanzas with a title in double angular brackets",
        "",
    ]
    assert overlapping(texts, references) == [0, 1]


def test_mix_keeps_every_assistant_row_and_weights_the_rest():
    assert mix_counts(600, DEFAULT_WEIGHTS) == {
        ASSISTANT: 600,
        INSTRUCTION_FOLLOWING: 200,
        FUNCTION_CALL: 100,
        MATH: 100,
    }
    with pytest.raises(ValueError, match="share"):
        mix_counts(600, {ASSISTANT: 1.0})
    pools = {
        ASSISTANT: [{"id": f"a{i}"} for i in range(60)],
        INSTRUCTION_FOLLOWING: [{"id": f"i{i}", "source": INSTRUCTION_FOLLOWING} for i in range(50)],
        FUNCTION_CALL: [{"id": f"f{i}", "source": FUNCTION_CALL} for i in range(10)],
        MATH: [{"id": f"m{i}", "source": MATH} for i in range(10)],
    }
    mixed = build_mix(pools, DEFAULT_WEIGHTS, "seed")
    assert mixed == build_mix(pools, DEFAULT_WEIGHTS, "seed")
    counts = {source: sum(task_source(task) == source for task in mixed) for source in pools}
    assert counts == {ASSISTANT: 60, INSTRUCTION_FOLLOWING: 20, FUNCTION_CALL: 10, MATH: 10}
    with pytest.raises(ValueError, match="holds 9"):
        build_mix({**pools, MATH: pools[MATH][:9]}, DEFAULT_WEIGHTS, "seed")


def test_rows_share_one_schema_across_sources():
    assistant = multitask_row(build_split("train", 3)[0])
    other = multitask_row(math_task({
        "prompt": "q", "source_prompt": [{"role": "user", "content": "q"}],
        "reward_model": {"ground_truth": "1"}, "extra_info": {"index": "i"},
    }))  # fmt: skip
    assert set(assistant) == set(other) and assistant["source"] == ASSISTANT and other["surfaces"] == []
    assert task_source(json.loads(assistant["answer"])) == ASSISTANT and json.loads(other["answer"])["source"] == MATH


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
