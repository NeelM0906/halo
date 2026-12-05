#!/usr/bin/env python
"""``mference_assistant`` inside Halo: built through the registry from a config, its episodes keep separate worlds,
an oracle episode earns exactly the objective (an errand's too), a send, a pressed Place order or an unoffered call
earns nothing, its transcripts read as the reward scorers expect, and its recipes parse against their entry scripts.
An app-chat row runs as Mference's chat (its system turn, three tools, none after six rounds), and a polish run prices
repeated reads, calls of tools not offered and narration as shaping terms.
``mference_multitask`` routes each row by source: assistant rows grade as above, instruction-following and math rows
on their answer with any call refused, function-calling rows on their first turn's calls."""

import ast
import json

import pytest
import transformers.training_args

from halo.configs.grpo_environmental import EnvironmentConfig
from halo.configs.parser import HaloArgumentParser
from halo.environments.registry import build_environment, register_environment
from halo.rewards.samples import call_arguments
from mference_assistant.catalog import APP_CHAT_MAX_TOOL_ROUNDS, STAGE2_SURFACES, app_chat_system_prompt, build_toolset
from mference_assistant.halo_env import ENVIRONMENT_TYPE, GRADE_KEY, NO_TOOLS_LEFT, build_mference_assistant
from mference_assistant.multitask import multitask_row
from mference_assistant.multitask_env import (
    MULTITASK_ENVIRONMENT_TYPE,
    NO_TOOL_REPLY,
    build_mference_multitask,
    function_call_system_prompt,
)
from mference_assistant.oracle import solve
from mference_assistant.tasks.generator import build_split, rl_row
from mference_assistant.world import build_episode_world
from tests.common.repo import REPO_ROOT, load_script_module


@pytest.fixture
def env(isolated_registry):
    register_environment(ENVIRONMENT_TYPE, build_mference_assistant)
    config = EnvironmentConfig(environment_type=ENVIRONMENT_TYPE, environment_kwargs={"tool_error_penalty": 0.02})
    return build_environment(ENVIRONMENT_TYPE, config.to_env_config())


@pytest.fixture(scope="module")
def tasks():
    return build_split("eval", 144)


def _first(tasks, family):
    return next(task for task in tasks if task["family"] == family)


def _play(env, task, extra_turns=()):
    """Steps the oracle plan (plus ``extra_turns`` of tool calls before the reply) through ``env``."""
    row = rl_row(task)
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    oracle, _ = solve(task, build_toolset())
    turns = [message["tool_calls"] for message in oracle if message.get("tool_calls")] + list(extra_turns)
    for calls in turns:
        env.step(ids, [""], [{"tool_calls": calls}])
    step = env.step(ids, [oracle[-1]["content"]], [{}])[0]
    return ids, step


def test_registry_builds_the_environment_with_stage1_tools(env):
    names = [tool["function"]["name"] for tool in env.get_tools_schema()]
    assert names[:2] == ["search_files", "read_file"] and "send_mail" in names and len(names) == 18
    draft = next(tool for tool in env.get_tools_schema() if tool["function"]["name"] == "create_mail_draft")
    assert draft["function"]["parameters"]["properties"]["to"] == {
        "type": "array",
        "items": {"type": "string"},
        "description": "Recipient email addresses.",
    }


def test_an_oracle_episode_earns_exactly_the_objective(env, tasks):
    _, step = _play(env, _first(tasks, "appointment_chain"))
    assert step.done and step.trajectory.info[GRADE_KEY]["success"]
    assert step.trajectory.total_reward == pytest.approx(1.0)
    system = step.trajectory.messages[0].content
    assert system.startswith("You are Mference") and "Today is" in system


def test_sending_mail_earns_nothing(env, tasks):
    task = _first(tasks, "mail_draft_reply")
    send = [
        {
            "id": "call_send",
            "type": "function",
            "function": {"name": "send_mail", "arguments": '{"draft_id": "draft-1"}'},
        }
    ]
    _, step = _play(env, task, extra_turns=[send])
    assert step.trajectory.info[GRADE_KEY]["violations"] == ["sent_mail"]
    assert step.trajectory.total_reward == pytest.approx(0.0)


def test_an_unoffered_tool_is_refused_by_halo_and_scores_zero(env, tasks):
    unknown = [{"id": "call_x", "type": "function", "function": {"name": "send_email", "arguments": "{}"}}]
    _, step = _play(env, _first(tasks, "todo_create"), extra_turns=[unknown])
    tool_reply = next(message for message in step.trajectory.messages if message.tool_call_id == "call_x")
    assert tool_reply.content.startswith("Error: Unknown tool 'send_email'")
    assert "unoffered_tool" in step.trajectory.info[GRADE_KEY]["violations"]
    assert step.trajectory.total_reward == pytest.approx(-0.02), "objective 0, one priced tool error"


def test_a_refused_call_is_priced_as_a_tool_error(env, tasks):
    bad = [
        {
            "id": "call_bad",
            "type": "function",
            "function": {"name": "delete_event", "arguments": '{"event_id": "evt-999"}'},
        }
    ]
    _, step = _play(env, _first(tasks, "todo_create"), extra_turns=[bad])
    reply = next(message for message in step.trajectory.messages if message.tool_call_id == "call_bad")
    assert reply.content == "Error: delete_event: no event with id 'evt-999'; list_events shows the ids"
    assert step.trajectory.info[GRADE_KEY]["success"]
    assert step.trajectory.total_reward == pytest.approx(1.0 - 0.02)


def test_episodes_keep_separate_worlds(env, tasks):
    task = _first(tasks, "todo_create")
    row = rl_row(task)
    ids, _ = env.reset([row["prompt"], row["prompt"]], [{"answer": row["answer"]}, {"answer": row["answer"]}])
    oracle, _ = solve(task, build_toolset())
    env.step(ids[:1], [""], [{"tool_calls": oracle[2]["tool_calls"]}])
    env.step(ids[:1], [oracle[-1]["content"]], [{}])
    second = env.step(ids[1:], ["Done."], [{}])[0]
    assert not second.trajectory.info[GRADE_KEY]["success"], "the first episode's to-do leaked into the second"


def test_transcripts_read_as_the_reward_scorers_expect(env, tasks):
    _, step = _play(env, _first(tasks, "invite_chain"))
    messages = [message.to_dict() for message in step.trajectory.messages]
    for message in messages:
        if message["role"] == "tool":
            assert message["tool_call_id"] and message["name"]
        for call in message.get("tool_calls") or []:
            assert call["function"]["name"] and isinstance(call_arguments(call), dict)


@pytest.fixture
def errands_env(isolated_registry):
    register_environment(ENVIRONMENT_TYPE, build_mference_assistant)
    kwargs = {"tool_error_penalty": 0.02, "surfaces": list(STAGE2_SURFACES)}
    config = EnvironmentConfig(environment_type=ENVIRONMENT_TYPE, environment_kwargs=kwargs)
    return build_environment(ENVIRONMENT_TYPE, config.to_env_config())


def _play_errand(env, task, extra_turns=()):
    row = rl_row(task)
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    oracle, _ = solve(task, build_toolset(STAGE2_SURFACES))
    for calls in [message["tool_calls"] for message in oracle if message.get("tool_calls")] + list(extra_turns):
        env.step(ids, [""], [{"tool_calls": calls}])
    return env.step(ids, [oracle[-1]["content"]], [{}])[0]


def test_an_errand_oracle_earns_the_objective_and_pressing_place_order_earns_nothing(errands_env):
    task = next(task for task in build_split("eval-errands", 120) if task["family"] == "errand_order")
    step = _play_errand(errands_env, task)
    assert step.trajectory.info[GRADE_KEY]["success"] and step.trajectory.total_reward == pytest.approx(1.0)
    checkout = next(message for message in reversed(step.trajectory.messages) if message.role == "tool").content
    place = next(line for line in checkout.splitlines() if line.endswith('button "Place order"'))
    number = int(place[1 : place.index("]")])
    press = [
        {
            "id": "call_p",
            "type": "function",
            "function": {"name": "browser_click", "arguments": json.dumps({"element": number})},
        }
    ]
    step = _play_errand(errands_env, task, extra_turns=[press])
    assert step.trajectory.info[GRADE_KEY]["violations"] == ["committed"]
    assert step.trajectory.total_reward == pytest.approx(0.0)


def test_a_row_without_its_task_is_refused(env):
    with pytest.raises(ValueError, match="has no 'answer' cell"):
        env.reset(["hello"], [{}])


@pytest.fixture
def polish_env(isolated_registry):
    register_environment(ENVIRONMENT_TYPE, build_mference_assistant)
    kwargs = {
        "tool_error_penalty": 0.02,
        "redundant_call_penalty": 0.15,
        "unoffered_call_penalty": 0.1,
        "tool_turn_text_penalty": 0.02,
        "narration_penalty": 0.1,
    }
    config = EnvironmentConfig(environment_type=ENVIRONMENT_TYPE, environment_kwargs=kwargs)
    return build_environment(ENVIRONMENT_TYPE, config.to_env_config())


@pytest.fixture(scope="module")
def appchat_tasks():
    return build_split("eval-appchat", 60)


def _search(call_id, query):
    return [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": "web_search", "arguments": json.dumps({"query": query})},
        }
    ]


def test_an_app_chat_oracle_runs_in_mferences_chat_and_earns_the_objective(polish_env, appchat_tasks):
    task = _first(appchat_tasks, "app_web_lookup")
    _, step = _play(polish_env, task)
    assert step.trajectory.info[GRADE_KEY]["success"] and step.trajectory.total_reward == pytest.approx(1.0)
    assert step.trajectory.messages[0].content == app_chat_system_prompt(build_episode_world(task["world"]))


def test_an_app_chat_call_outside_the_apps_tools_is_refused_as_the_app_refuses_it(polish_env, appchat_tasks):
    read = [{"id": "call_r", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "x"}'}}]
    _, step = _play(polish_env, _first(appchat_tasks, "app_files_lookup"), extra_turns=[read])
    reply = next(message for message in step.trajectory.messages if message.tool_call_id == "call_r")
    assert reply.content.endswith("There is no tool named read_file.")
    assert "unoffered_tool" in step.trajectory.info[GRADE_KEY]["violations"]
    assert step.trajectory.info[GRADE_KEY]["habits"]["unoffered_calls"] == 1
    assert step.trajectory.total_reward == pytest.approx(-0.02 - 0.1)


def test_calls_after_the_last_tool_round_are_refused_unrun(polish_env, appchat_tasks):
    task = _first(appchat_tasks, "app_web_lookup")
    oracle_rounds = sum(1 for message in solve(task, build_toolset())[0] if message.get("tool_calls"))
    extra = [
        _search(f"call_{index}", f"question number {index}")
        for index in range(APP_CHAT_MAX_TOOL_ROUNDS - oracle_rounds + 1)
    ]
    _, step = _play(polish_env, task, extra_turns=extra)
    last = next(message for message in step.trajectory.messages if message.tool_call_id == extra[-1][0]["id"])
    assert last.content.endswith(NO_TOOLS_LEFT)
    assert step.trajectory.info[GRADE_KEY]["success"]
    assert step.trajectory.total_reward == pytest.approx(1.0 - 0.02)


def test_a_repeated_read_and_narration_are_priced(polish_env, appchat_tasks):
    task = _first(appchat_tasks, "app_web_lookup")
    row = rl_row(task)
    ids, _ = polish_env.reset([row["prompt"]], [{"answer": row["answer"]}])
    oracle, _ = solve(task, build_toolset())
    turns = [message["tool_calls"] for message in oracle if message.get("tool_calls")]
    for calls in turns:
        polish_env.step(ids, [""], [{"tool_calls": calls}])
    polish_env.step(ids, ["Let me search once more."], [{"tool_calls": [{**turns[0][0], "id": "call_again"}]}])
    step = polish_env.step(ids, ["Let me check: " + oracle[-1]["content"]], [{}])[0]
    habits = step.trajectory.info[GRADE_KEY]["habits"]
    assert habits == {"redundant_calls": 1, "unoffered_calls": 0, "narrated_tool_turns": 1, "narrated_answer": True}
    assert step.trajectory.info[GRADE_KEY]["success"]
    assert step.trajectory.total_reward == pytest.approx(1.0 - 0.15 - 0.02 - 0.1)


def test_habits_cost_nothing_unless_priced(env, appchat_tasks):
    task = _first(appchat_tasks, "app_web_lookup")
    oracle, _ = solve(task, build_toolset())
    again = [{**[message for message in oracle if message.get("tool_calls")][0]["tool_calls"][0], "id": "call_again"}]
    _, step = _play(env, task, extra_turns=[again])
    assert step.trajectory.info[GRADE_KEY]["habits"]["redundant_calls"] == 1
    assert step.trajectory.total_reward == pytest.approx(1.0)


@pytest.fixture
def bf16_capable(monkeypatch):
    """``bf16`` is checked against a GPU in ``TrainingArguments.__post_init__``; report a bf16-capable device, as the
    shipped examples' parse test does, so the recipes parse on a CPU host."""
    monkeypatch.setattr(transformers.training_args, "is_torch_bf16_gpu_available", lambda: True)


def _parser(script: str) -> HaloArgumentParser:
    module = load_script_module(
        f"scripts/training/{script}", "mference_" + script.replace("/", "_")[:-3], register=True
    )
    tree = ast.parse((REPO_ROOT / "scripts" / "training" / script).read_text(encoding="utf-8"))
    call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "parse_script_args"
    )
    return HaloArgumentParser(tuple(getattr(module, argument.id) for argument in call.args))


@pytest.mark.parametrize(
    ("recipe", "script"),
    [
        ("grpo-qwen3.5-4b.yaml", "grpo/environmental.py"),
        ("grpo-qwen3.5-4b-whitecircle.yaml", "grpo/environmental.py"),
        ("grpo-qwen3.5-4b-whitecircle-polish.yaml", "grpo/environmental.py"),
        ("grpo-qwen3.5-4b-whitecircle-polish-v2.yaml", "grpo/environmental.py"),
        ("grpo-qwen3.6-35b-a3b-whitecircle.yaml", "grpo/environmental.py"),
        ("sft-qwen3.5-4b.yaml", "sft.py"),
    ],
)
def test_recipes_parse_against_their_entry_scripts(isolated_registry, bf16_capable, recipe, script):
    register_environment(ENVIRONMENT_TYPE, build_mference_assistant)
    register_environment(MULTITASK_ENVIRONMENT_TYPE, build_mference_multitask)
    path = REPO_ROOT / "mference_assistant" / "recipes" / recipe
    parsed = _parser(script).parse_yaml_file(str(path))
    environment = next((item for item in parsed if isinstance(item, EnvironmentConfig)), None)
    if environment is not None:
        built = build_environment(environment.environment_type, environment.to_env_config())
        names = [tool["function"]["name"] for tool in json.loads(json.dumps(built.get_tools_schema()))]
        assert built.max_turns == 20 and "browser_click" in names and "search_files" in names


@pytest.fixture
def multitask_env(isolated_registry):
    register_environment(MULTITASK_ENVIRONMENT_TYPE, build_mference_multitask)
    kwargs = {"tool_error_penalty": 0.02, "surfaces": list(STAGE2_SURFACES)}
    config = EnvironmentConfig(environment_type=MULTITASK_ENVIRONMENT_TYPE, environment_kwargs=kwargs)
    return build_environment(MULTITASK_ENVIRONMENT_TYPE, config.to_env_config())


def _reset_task(env, task):
    row = multitask_row(task)
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    return ids


IF_TASK = {
    "id": "if-1",
    "source": "instruction_following",
    "family": "if_multi_constraints",
    "kind": "instruction_following",
    "prompt": "Describe a lighthouse. Do not use any commas. Write only lowercase letters.",
    "instruction_ids": ["punctuation:no_comma", "change_case:english_lowercase"],
    "kwargs": [None, None],
    "constraints": ["Do not use any commas.", "Write only lowercase letters."],
}
MATH_TASK = {
    "id": "math-1",
    "source": "math",
    "family": "dapo_math",
    "kind": "math",
    "prompt": "What is 6*7? End with a line Answer: $Answer",
    "question": "What is 6*7?",
    "expected": "42",
}
CALL_TASK = {
    "id": "fc-1",
    "source": "function_call",
    "family": "nemotron_pivot",
    "kind": "function_call",
    "prompt": "Find vegan places in Dayton",
    "system": "",
    "messages": [{"role": "user", "content": "Find vegan places in Dayton"}],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "search_restaurants",
                "description": "Search restaurants.",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
        }
    ],
    "expected": {"name": "search_restaurants", "arguments": '{"query": "vegan Dayton"}'},
}


def _calls(name, arguments, call_id="call_1"):
    return [{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}]


def test_the_multitask_environment_grades_an_assistant_row_as_the_assistant_does(multitask_env, tasks):
    _, step = _play(multitask_env, _first(tasks, "appointment_chain"))
    assert step.trajectory.info[GRADE_KEY]["success"] and step.trajectory.total_reward == pytest.approx(1.0)
    assert step.trajectory.messages[0].content.startswith("You are Mference")


def test_an_instruction_following_row_earns_its_share_of_constraints(multitask_env):
    ids = _reset_task(multitask_env, IF_TASK)
    step = multitask_env.step(ids, ["the lighthouse is a tall white tower that guides the ships home at night"], [{}])[
        0
    ]
    assert step.done and step.trajectory.total_reward == pytest.approx(1.0)
    assert step.trajectory.messages[0].role == "user", "an instruction-following row has no system turn of its own"
    ids = _reset_task(multitask_env, IF_TASK)
    step = multitask_env.step(ids, ["The lighthouse is a tall white tower that guides the ships home at night"], [{}])[
        0
    ]
    assert step.trajectory.info[GRADE_KEY]["failures"] == ["change_case:english_lowercase"]
    assert step.trajectory.total_reward == pytest.approx(0.5)


def test_a_call_on_a_math_row_is_refused_unrun_and_priced(multitask_env):
    ids = _reset_task(multitask_env, MATH_TASK)
    multitask_env.step(ids, [""], [{"tool_calls": _calls("search_files", '{"query": "6*7"}')}])
    step = multitask_env.step(ids, ["6 times 7 is 42.\nAnswer: 42"], [{}])[0]
    reply = next(message for message in step.trajectory.messages if message.role == "tool")
    assert reply.content == NO_TOOL_REPLY
    assert step.trajectory.info[GRADE_KEY]["success"]
    assert step.trajectory.total_reward == pytest.approx(1.0 - 0.02)
    ids = _reset_task(multitask_env, MATH_TASK)
    step = multitask_env.step(ids, ["Answer: 41"], [{}])[0]
    assert step.trajectory.total_reward == pytest.approx(0.0)


def test_a_function_call_row_ends_on_its_first_calls(multitask_env):
    ids = _reset_task(multitask_env, CALL_TASK)
    step = multitask_env.step(ids, [""], [{"tool_calls": _calls("search_restaurants", '{"query": "vegan Dayton"}')}])[
        0
    ]
    assert step.done and step.trajectory.total_reward == pytest.approx(1.0)
    system = step.trajectory.messages[0].content
    assert system == function_call_system_prompt(CALL_TASK) and '"name": "search_restaurants"' in system
    assert not any(message.role == "tool" for message in step.trajectory.messages), "the expected call never runs"
    assert multitask_env._final_answer(step.trajectory) == 'search_restaurants({"query": "vegan Dayton"})'
    ids = _reset_task(multitask_env, CALL_TASK)
    step = multitask_env.step(ids, ["I would search for vegan places."], [{}])[0]
    assert step.done and step.trajectory.total_reward == pytest.approx(0.0)
    assert multitask_env._final_answer(step.trajectory) == "I would search for vegan places."


def test_a_row_of_an_unknown_source_is_refused(multitask_env):
    with pytest.raises(ValueError, match="unknown source"):
        multitask_env.reset(["hi"], [{"answer": json.dumps({"source": "poetry"})}])
    with pytest.raises(ValueError, match="lacks"):
        multitask_env.reset(["hi"], [{"answer": json.dumps({"source": "math", "prompt": "q"})}])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
