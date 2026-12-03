#!/usr/bin/env python
"""``mference_assistant`` inside Halo: built through the registry from a config, its episodes keep separate worlds,
an oracle episode earns exactly the objective (an errand's too), a send, a pressed Place order or an unoffered call
earns nothing, its transcripts read as the reward scorers expect, and its recipes parse against their entry scripts
(the Inkling-2-Mini one targeting the text attention's linears alone)."""

import ast
import json
import re

import pytest
import transformers.training_args

from halo.configs.grpo_environmental import EnvironmentConfig
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.environments.registry import build_environment, register_environment
from halo.rewards.samples import call_arguments
from mference_assistant.catalog import STAGE2_SURFACES, build_toolset
from mference_assistant.halo_env import ENVIRONMENT_TYPE, GRADE_KEY, build_mference_assistant
from mference_assistant.oracle import solve
from mference_assistant.tasks.generator import build_split, rl_row
from tests.common.repo import REPO_ROOT, load_script_module

# One of Inkling-2-Mini's text-attention linears, as PEFT names it.
MINI_ATTENTION_LINEAR = "base_model.model.model.language_model.layers.7.self_attn.relative_position_bias.linear"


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
        ("sft-qwen3.5-4b.yaml", "sft.py"),
        ("offline-grpo-inkling2-mini.yaml", "grpo/offline.py"),
    ],
)
def test_recipes_parse_against_their_entry_scripts(isolated_registry, bf16_capable, recipe, script):
    register_environment(ENVIRONMENT_TYPE, build_mference_assistant)
    path = REPO_ROOT / "mference_assistant" / "recipes" / recipe
    parsed = _parser(script).parse_yaml_file(str(path))
    environment = next((item for item in parsed if isinstance(item, EnvironmentConfig)), None)
    if environment is not None:
        built = build_environment(environment.environment_type, environment.to_env_config())
        names = [tool["function"]["name"] for tool in json.loads(json.dumps(built.get_tools_schema()))]
        assert built.max_turns == 20 and "browser_click" in names and "search_files" in names
    offline = next((item for item in parsed if isinstance(item, OfflineGRPOConfig)), None)
    if offline is not None:
        model = next(item for item in parsed if isinstance(item, ModelArguments))
        script = next(item for item in parsed if isinstance(item, OfflineGRPOScriptArguments))
        assert model.use_peft and re.fullmatch(model.lora_target_modules, MINI_ATTENTION_LINEAR)
        assert not re.fullmatch(model.lora_target_modules, MINI_ATTENTION_LINEAR.replace("language_model", "visual"))
        assert offline.kl_beta > 0 and offline.drop_degenerate_groups and offline.max_prompt_length is None
        assert script.tools_field == "tools" and offline.gradient_checkpointing_kwargs == {"use_reentrant": True}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
