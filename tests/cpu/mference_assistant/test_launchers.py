#!/usr/bin/env python
"""The Hugging Face Jobs launches: each job runs the staged checkout over the image's code, every repository path a
command names exists, the GRPO pair shares one network group with the trainer pointed at the vLLM alias, and the
staged tree is the committed one."""

import argparse
import re
import shlex
import subprocess

import pytest

from scripts.environments.mference_assistant import launch_assistant_jobs as launch
from tests.common.repo import REPO_ROOT


def _args(job: str, **overrides) -> argparse.Namespace:
    values = {
        "job": job,
        "namespace": "someone",
        "bucket": "halo-runs",
        "model": "Qwen/Qwen3.5-4B",
        "run_name": "baseline",
        "flavor": "h200",
        "train_flavor": "rtx-pro-6000",
        "timeout": "4h",
        "seeds": 3,
        "thinking": "off",
        "split": "eval",
        "recipe": launch.GRPO_RECIPE,
        "secret": [],
        "trainer_arg": [],
    }
    return argparse.Namespace(**(values | overrides))


def _script(command: list[str]) -> str:
    return command[command.index("--") + 3]


@pytest.mark.parametrize("job", ["eval", "sft", "grpo"])
def test_every_job_runs_the_staged_checkout_and_names_real_paths(job):
    for command in launch.build_jobs(_args(job), "/stage"):
        assert command[:3] == ["hf", "jobs", "run"] and "/stage:/overlay:ro" in command
        assert "hf://buckets/someone/halo-runs:/outputs" in command
        script = _script(command)
        image = command[command.index("--") - 1]
        if image == launch.TRAIN_IMAGE:
            assert command[command.index("--flavor") + 1] == "rtx-pro-6000"
            assert launch.TRAIN_ATTENTION in _script(command), "the RTX PRO 6000 runs SDPA attention"
            assert script.startswith("set -euo pipefail; cp -a /overlay/. /workspace/ && cd /workspace")
        for path in re.findall(r"(?:/overlay/|\b)((?:scripts|mference_assistant|jinja-templates)/[\w./-]+)", script):
            assert (REPO_ROOT / path).exists(), f"{job} names {path}, which the checkout does not have"


def test_grpo_pairs_the_trainer_with_the_vllm_alias():
    server, trainer = launch.build_jobs(_args("grpo"), "/stage")
    group = server[server.index("--network-group") + 1]
    assert trainer[trainer.index("--network-group") + 1] == group
    assert server[server.index("--network-alias") + 1] == "vllm"
    assert "--rollout_server_url=http://${HF_NETWORK_GROUP_PREFIX}vllm:8000" in _script(trainer)
    serve = _script(server)
    for flag in ("--return-tokens-as-token-ids", "--weight-transfer-config", "--tool-call-parser qwen3_xml"):
        assert flag in serve
    environment = {server[index + 1] for index, part in enumerate(server) if part == "-e"}
    assert {"VLLM_SERVER_DEV_MODE=1", "VLLM_ENFORCE_STRICT_TOOL_CALLING=0"} <= environment


@pytest.mark.parametrize("job", ["eval", "sft", "grpo"])
def test_job_names_and_groups_take_the_characters_hf_jobs_accepts(job):
    for command in launch.build_jobs(_args(job, run_name="Qwen3.5-4B_grpo.smoke"), "/stage"):
        for flag in ("--name", "--network-group"):
            if flag in command:
                assert re.fullmatch(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?", command[command.index(flag) + 1]), command
        if "/outputs/" in _script(command):
            assert "/outputs/Qwen3.5-4B_grpo.smoke" in _script(command), "the output folder keeps the run name"


def test_trainer_overrides_reach_only_the_trainer():
    server, trainer = launch.build_jobs(_args("grpo", trainer_arg=["max_steps=5", "save_steps=5"]), "/stage")
    assert _script(trainer).endswith(f"{launch.TRAIN_ATTENTION} --max_steps=5 --save_steps=5")
    assert "max_steps" not in _script(server)
    (sft,) = launch.build_jobs(_args("sft", trainer_arg=["num_train_epochs=1"]), "/stage")
    assert _script(sft).endswith("--num_train_epochs=1")


def test_recipe_and_secrets_reach_only_the_trainer():
    recipe = "mference_assistant/recipes/grpo-qwen3.5-4b-whitecircle.yaml"
    server, trainer = launch.build_jobs(_args("grpo", recipe=recipe, secret=["WHITECIRCLE_API_KEY"]), "/stage")
    assert f"train_assistant_grpo.py {recipe} " in _script(trainer)
    trainer_secrets = {trainer[index + 1] for index, part in enumerate(trainer) if part == "--secrets"}
    server_secrets = {server[index + 1] for index, part in enumerate(server) if part == "--secrets"}
    assert trainer_secrets == {"HF_TOKEN", "WHITECIRCLE_API_KEY"}
    assert server_secrets == {"HF_TOKEN"}, "the rollout server never holds the reward key"
    assert not any("WHITECIRCLE_API_KEY=" in part for part in server + trainer), "the key goes by name, not value"


def test_eval_serves_and_scores_in_one_job():
    (command,) = launch.build_jobs(_args("eval", seeds=5, thinking="on", split="eval-errands"), "/stage")
    assert command[command.index("--") - 1] == launch.VLLM_IMAGE
    script = _script(command)
    assert "vllm serve Qwen/Qwen3.5-4B" in script and "--split eval-errands --seeds 5 --thinking on" in script
    assert "export PYTHONPATH" not in script, "the server keeps the image's PYTHONPATH (its vLLM patches)"
    assert (
        "echo $? > /outputs/baseline/vllm.exit" in script
        and "--server-exit-file /outputs/baseline/vllm.exit" in script
    )
    assert (
        "PYTHONPATH=/overlay python3 /overlay/scripts/environments/mference_assistant/evaluate_assistant.py" in script
    )
    assert shlex.split(script)  # one well-formed shell string


@pytest.mark.skipif(not (REPO_ROOT / ".git").exists(), reason="staging archives a git checkout; this tree has no .git")
def test_staging_copies_the_committed_tree(tmp_path):
    staged = launch.stage_code(tmp_path / "stage")
    head = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True).split()
    assert (staged / "mference_assistant" / "halo_env.py").is_file()
    assert (staged / launch.GRPO_RECIPE).is_file() and (staged / "AGENTS.md").exists()
    assert not (staged / ".git").exists() and len(head) > 100


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
