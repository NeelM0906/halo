#!/usr/bin/env python
"""The mference_assistant GRPO recipes parse under the environmental GRPO script's own parser, and the Ministral 3
recipe keeps what its serving and the Qwen3.5-4B White Circle run fixed: the same environment and policy term, its
own template, and an episode that fits the 16,384-token window its server stops at."""

from pathlib import Path

import pytest
from ruamel.yaml import YAML

from tests.common.repo import REPO_ROOT
from tests.cpu.config.test_examples_parse import (
    ENV_GRPO_SCRIPT,
    _bf16_capable,  # noqa: F401 — autouse fixture: validate the configs as a training host does
    parsed_field,
    parser_for,
)

RECIPES = REPO_ROOT / "mference_assistant" / "recipes"
MINISTRAL = RECIPES / "grpo-ministral3-8b-whitecircle.yaml"
MINISTRAL_STAGE1 = RECIPES / "grpo-ministral3-8b-stage1.yaml"
MINISTRAL_PHASE3 = RECIPES / "grpo-ministral3-8b-phase3.yaml"
MINISTRAL_RL_TEMPLATE = "jinja-templates/ministral3/ministral3-rl.jinja"
QWEN_WHITECIRCLE = RECIPES / "grpo-qwen3.5-4b-whitecircle.yaml"
# The server's --max-model-len for Ministral 3 on the config.json route: the tower's llama-4 query scale start.
MINISTRAL_SERVED_WINDOW = 16384
_yaml = YAML(typ="safe")


@pytest.mark.parametrize("recipe", sorted(RECIPES.glob("grpo-*.yaml")), ids=lambda path: path.name)
def test_every_grpo_recipe_parses_under_the_environmental_script(recipe: Path):
    parsed = parser_for(ENV_GRPO_SCRIPT).parse_yaml_file(str(recipe))
    assert parsed_field(parsed, "environment_type") in ("mference_assistant", "mference_multitask")


def test_ministral_recipe_trains_full_weights_on_the_rl_template():
    parsed = parser_for(ENV_GRPO_SCRIPT).parse_yaml_file(str(MINISTRAL))
    assert parsed_field(parsed, "model_name_or_path") == "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    assert parsed_field(parsed, "chat_template") == MINISTRAL_RL_TEMPLATE, "the release's, nudging past an empty turn"
    assert parsed_field(parsed, "force_chat_template") is True, "the shipped template differs"
    assert parsed_field(parsed, "use_peft") is False, "Ministral 3 refuses rollout_adapter_sync"
    assert parsed_field(parsed, "use_liger_kernel") is False
    assert parsed_field(parsed, "attn_implementation") == "sdpa"
    assert parsed_field(parsed, "rollout_thinking") is True, "its template has no enable_thinking switch to close"
    assert parsed_field(parsed, "beta") == 0.01, "unanchored at 1e-6 the warm-up collapsed by step 9"
    assert parsed_field(parsed, "learning_rate") == 5.0e-07
    assert parsed_field(parsed, "max_grad_norm") == 1.0
    assert parsed_field(parsed, "gradient_accumulation_steps") == 8, "a group of eight never straddles ranks"
    assert parsed_field(parsed, "rollout_temperature") <= 0.8, "at 1.0 the base model drew too few Errands solves"
    assert parsed_field(parsed, "max_steps") % parsed_field(parsed, "save_steps") == 0
    assert parsed_field(parsed, "drop_degenerate_groups") is True
    assert parsed_field(parsed, "balance_token_mass") is True
    assert parsed_field(parsed, "rollout_actor_budget") <= 16, "more actors exhaust the container's threads"


def test_ministral_episode_fits_the_served_window():
    parsed = parser_for(ENV_GRPO_SCRIPT).parse_yaml_file(str(MINISTRAL))
    episode = parsed_field(parsed, "rollout_max_episode_tokens")
    turn = parsed_field(parsed, "rollout_max_tokens")
    assert episode is not None and turn <= episode < MINISTRAL_SERVED_WINDOW


def test_ministral_recipe_keeps_the_qwen_runs_environment_and_policy_term():
    ministral, qwen = _yaml.load(MINISTRAL), _yaml.load(QWEN_WHITECIRCLE)
    for key in ("environment_type", "max_turns", "rewards", "dataset", "num_generations"):
        assert ministral[key] == qwen[key], key
    shaping = {"tool_error_penalty", "length_cutoff_penalty"}
    ministral_env = {k: v for k, v in ministral["environment_kwargs"].items() if k not in shaping}
    assert ministral_env == {k: v for k, v in qwen["environment_kwargs"].items() if k not in shaping}
    assert ministral["environment_kwargs"]["tool_error_penalty"] == 0.05, "an answer wrapped in an unknown tool call"


def test_ministral_phase3_changes_only_the_environment_and_its_data():
    phase2, phase3 = _yaml.load(MINISTRAL), _yaml.load(MINISTRAL_PHASE3)
    changed = {key for key in phase2.keys() | phase3.keys() if phase2.get(key) != phase3.get(key)}
    assert changed == {"environment_type", "dataset", "output_dir"}
    assert phase3["environment_type"] == "mference_multitask"
    assert phase3["dataset"] == ["data/mference_assistant/train_multitask.jsonl"]


def test_ministral_stage1_warmup_anchors_and_charges_cut_turns_and_rejected_calls():
    parsed = parser_for(ENV_GRPO_SCRIPT).parse_yaml_file(str(MINISTRAL_STAGE1))
    warmup, full = _yaml.load(MINISTRAL_STAGE1), _yaml.load(MINISTRAL)
    assert warmup["rewards"] == [{"source": "environment"}], "the White Circle term joins in phase 2"
    assert warmup["environment_kwargs"]["tool_error_penalty"] == 0.05, "an answer wrapped in an unknown tool call"
    assert warmup["environment_kwargs"]["turn_overflow_penalty"] == 0.2, "a cut episode scores below a wrong answer"
    assert warmup["environment_kwargs"]["length_cutoff_penalty"] == 0.1
    assert full["environment_kwargs"]["turn_overflow_penalty"] == 0.05, "0.2 cost hand-backs and abstains late"
    assert warmup["environment_kwargs"]["surfaces"] == full["environment_kwargs"]["surfaces"]
    assert warmup["dataset"] == ["data/mference_assistant/train.jsonl"]
    assert parsed_field(parsed, "rollout_temperature") == 0.7
    assert parsed_field(parsed, "scale_rewards_std_floor") == 0.1
    assert parsed_field(parsed, "max_steps") == 25
    assert parsed_field(parsed, "beta") == 0.01
    assert parsed_field(parsed, "learning_rate") == 5.0e-07
    assert parsed_field(parsed, "max_grad_norm") == 1.0
    assert parsed_field(parsed, "gradient_accumulation_steps") == 8, "a group of eight never straddles ranks"
    assert parsed_field(parsed, "save_strategy") == "steps", "saves the last step too, which phase 2 starts from"
    for key in (
        "model_name_or_path",
        "chat_template",
        "beta",
        "learning_rate",
        "max_grad_norm",
        "gradient_accumulation_steps",
        "scale_rewards_std_floor",
        "rollout_thinking",
        "use_peft",
        "num_generations",
        "rollout_actor_budget",
    ):
        assert parsed_field(parsed, key) == full[key], key


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
