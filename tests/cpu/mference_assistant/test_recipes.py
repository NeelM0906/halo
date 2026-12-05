#!/usr/bin/env python
"""The mference_assistant GRPO recipes parse under the environmental GRPO script's own parser, and the Gemma 4 recipe
keeps what Halo's shipped Gemma 4 LoRA recipe and the Qwen3.5-4B White Circle run fixed: the shipped model, template,
attention and adapters, the same environment and policy term, and an episode that fits the served window."""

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
GEMMA = RECIPES / "grpo-gemma4-26b-a4b-whitecircle.yaml"
GEMMA_SHIPPED = REPO_ROOT / "examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-code-contests-lora-ep1.yaml"
QWEN_WHITECIRCLE = RECIPES / "grpo-qwen3.5-4b-whitecircle.yaml"
# The server's --max-model-len for Gemma 4 in launch_assistant_jobs.py.
GEMMA_SERVED_WINDOW = 32768
_yaml = YAML(typ="safe")


@pytest.mark.parametrize("recipe", sorted(RECIPES.glob("grpo-*.yaml")), ids=lambda path: path.name)
def test_every_grpo_recipe_parses_under_the_environmental_script(recipe: Path):
    parsed = parser_for(ENV_GRPO_SCRIPT).parse_yaml_file(str(recipe))
    assert parsed_field(parsed, "environment_type") in ("mference_assistant", "mference_multitask")


def test_gemma_recipe_keeps_the_shipped_lora_recipes_model_settings():
    parsed = parser_for(ENV_GRPO_SCRIPT).parse_yaml_file(str(GEMMA))
    shipped = _yaml.load(GEMMA_SHIPPED)
    for key in (
        "model_name_or_path",
        "chat_template",
        "force_chat_template",
        "attn_implementation",
        "expert_parallel_size",
        "fsdp_reshard_after_forward",
        "use_peft",
        "lora_r",
        "lora_alpha",
        "lora_target_modules",
        "use_chunked_grpo_logprobs",
        "moe_balancing",
    ):
        assert parsed_field(parsed, key) == shipped[key], key
    assert parsed_field(parsed, "gradient_checkpointing_kwargs") == shipped["gradient_checkpointing_kwargs"]


def test_gemma_recipe_keeps_the_qwen_runs_environment_and_policy_term():
    gemma, qwen = _yaml.load(GEMMA), _yaml.load(QWEN_WHITECIRCLE)
    for key in ("environment_type", "max_turns", "environment_kwargs", "rewards", "dataset", "num_generations"):
        assert gemma[key] == qwen[key], key


def test_gemma_recipe_keeps_the_anti_collapse_guards():
    parsed = parser_for(ENV_GRPO_SCRIPT).parse_yaml_file(str(GEMMA))
    assert parsed_field(parsed, "scale_rewards_std_floor") == 0.1
    assert parsed_field(parsed, "rollout_actor_budget") <= 16, "more actors exhaust the container's threads"
    assert parsed_field(parsed, "drop_degenerate_groups") is True
    assert _yaml.load(GEMMA)["environment_kwargs"]["turn_overflow_penalty"] == 0.05


def test_gemma_episode_fits_the_served_window():
    parsed = parser_for(ENV_GRPO_SCRIPT).parse_yaml_file(str(GEMMA))
    episode = parsed_field(parsed, "rollout_max_episode_tokens")
    turn = parsed_field(parsed, "rollout_max_tokens")
    assert episode is not None and turn <= episode < GEMMA_SERVED_WINDOW


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
