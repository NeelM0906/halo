#!/usr/bin/env python
"""The Hugging Face Jobs launches: each job runs the staged checkout over the image's code, every repository path a
command names exists, the GRPO pair shares one network group with the trainer pointed at the vLLM alias, the
Inkling-2-Mini jobs serve the release (and an adapter) as the Modal app does and resume training, and the staged tree
is the committed one."""

import argparse
import ast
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
        "adapter": "",
        "init_checkpoint": "",
        "suites": "eval,eval-errands,general",
        "generate_arg": [],
        "tasks_file": "/outputs/r3/if-tasks/tasks.jsonl",
    }
    return argparse.Namespace(**(values | overrides))


def _script(command: list[str]) -> str:
    return command[command.index("--") + 3]


@pytest.mark.parametrize("job", launch.JOBS)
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


@pytest.mark.parametrize("job", launch.JOBS)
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


def test_inkling_eval_serves_the_adapter_and_skips_scored_suites():
    adapter = "/outputs/r1/adapter-300"
    (command,) = launch.build_jobs(_args("inkling-eval", run_name="r1-300", adapter=adapter), "/stage")
    assert command[command.index("--") - 1] == launch.INKLING_VLLM_IMAGE
    assert command[command.index("--flavor") + 1] == launch.INKLING_SERVE_FLAVOR, "the image has no Hopper kernels"
    script = _script(command)
    assert f"vllm serve {launch.INKLING_MODEL} --port 8000 {shlex.join(launch.INKLING_SERVING)}" in script
    assert f"--lora-modules {launch.INKLING_ADAPTER}={adapter}" in script
    assert script.count(f"--model {launch.INKLING_ADAPTER} ") == 2 and f"model={launch.INKLING_ADAPTER}," in script
    for suite in ("eval", "eval-errands"):
        assert f"[ -e /outputs/r1-300/{suite}/report.json ] || " in script and f"--split {suite} " in script
    assert "ls /outputs/r1-300/general/*/results_*.json" in script and launch.INKLING_GENERAL_GEN_KWARGS in script
    exit_file = launch.INKLING_EXIT_FILE
    assert not exit_file.startswith("/outputs") and f"echo $? > {exit_file}" in script
    assert script.count(f"--server-exit-file {exit_file}") == 2
    assert script.count("{ [ -e ") == 2 and "; } && { " in script, "a failed suite ends the job"
    (base,) = launch.build_jobs(_args("inkling-eval", suites="eval"), "/stage")
    assert "--lora-modules" not in _script(base) and f"--model {launch.INKLING_MODEL} " in _script(base)
    assert "lm_eval" not in _script(base)
    assert shlex.split(script)


def test_inkling_eval_scores_the_firecrawl_slice_under_the_errands_settings():
    (command,) = launch.build_jobs(_args("inkling-eval", run_name="base", suites="firecrawl"), "/stage")
    script = _script(command)
    tasks = "/overlay/mference_assistant/sources/eval-firecrawl/eval_firecrawl.jsonl"
    assert f"--out /outputs/base/firecrawl --split eval-errands --tasks {tasks} " in script
    assert (REPO_ROOT / tasks.removeprefix("/overlay/")).is_file()


def test_inkling_training_resumes_and_exports_every_checkpoint():
    (command,) = launch.build_jobs(_args("inkling-train", run_name="r1", trainer_arg=["max_steps=3"]), "/stage")
    assert command[command.index("--") - 1] == launch.INKLING_TRAIN_IMAGE
    script = _script(command)
    assert f"cp /outputs/r1/data/rows.jsonl {launch.INKLING_RECIPE_DATASET}" in script
    assert "if ls /outputs/r1/grpo/checkpoint-*/trainer_state.json" in script
    assert f"offline.py {launch.INKLING_RECIPE} --output_dir=/outputs/r1/grpo $resume $steps --max_steps=3" in script
    assert "export_inkling_adapter.py $ckpt /outputs/r1/adapter-$step" in script and "warm_start" not in script
    recipe = (REPO_ROOT / launch.INKLING_RECIPE).read_text()
    assert f"- {launch.INKLING_RECIPE_DATASET}" in recipe, "the job stages the rows where the recipe reads them"


def test_an_inkling_round_starts_from_the_earlier_rounds_adapter():
    init = "/outputs/r1/grpo/checkpoint-303"
    (command,) = launch.build_jobs(_args("inkling-train", run_name="r2", init_checkpoint=init), "/stage")
    script = _script(command)
    seed = (
        f"steps=--max_steps=$(python scripts/environments/mference_assistant/warm_start_inkling.py {init} "
        f"/outputs/r2/grpo --rows {launch.INKLING_RECIPE_DATASET} --recipe {launch.INKLING_RECIPE})"
    )
    # Seeded after the rows are staged and before the resume check, which then finds checkpoint-0.
    staged = script.index(f"cp /outputs/r2/data/rows.jsonl {launch.INKLING_RECIPE_DATASET}")
    assert staged < script.index(seed) < script.index("if ls /outputs/r2/grpo/checkpoint-*/trainer_state.json")
    assert "--output_dir=/outputs/r2/grpo $resume $steps &&" in script
    assert shlex.split(script)


def test_instruction_groups_sample_the_task_file_under_the_general_suites_settings():
    (command,) = launch.build_jobs(
        _args("inkling-generate-instructions", run_name="r3-if0", adapter="/outputs/r2/adapter-250",
              generate_arg=["limit=600"]),
        "/stage",
    )  # fmt: skip
    script = _script(command)
    assert command[command.index("--flavor") + 1] == launch.INKLING_SERVE_FLAVOR
    assert "--lora-modules tuned=/outputs/r2/adapter-250" in script
    assert "--tasks /outputs/r3/if-tasks/tasks.jsonl" in script and "--limit=600" in script
    assert "--model tuned --out /outputs/r3-if0/data --thinking default" in script
    with pytest.raises(SystemExit, match="--tasks-file"):
        launch.build_jobs(_args("inkling-generate-instructions", tasks_file=""), "/stage")


def test_the_whitecircle_job_alone_holds_the_key_and_writes_the_rows_training_reads():
    (command,) = launch.build_jobs(_args("inkling-whitecircle", run_name="r3"), "/stage")
    script = _script(command)
    secrets = {command[index + 1] for index, part in enumerate(command) if part == "--secrets"}
    assert secrets == {"HF_TOKEN", "WHITECIRCLE_API_KEY"}
    assert not any("WHITECIRCLE_API_KEY=" in part for part in command), "the key goes by name, not value"
    assert command[command.index("--flavor") + 1] == launch.WHITECIRCLE_FLAVOR
    assert f"--input /outputs/r3/{launch.INKLING_GRADER_ROWS}" in script
    assert script.endswith("cp /tmp/rows.jsonl /outputs/r3/data/rows.jsonl")
    (train,) = launch.build_jobs(_args("inkling-train", run_name="r3"), "/stage")
    assert "cp /outputs/r3/data/rows.jsonl " in _script(train), "training reads what the term wrote"
    for job in ("inkling-eval", "inkling-generate", "inkling-generate-instructions", "inkling-train"):
        (other,) = launch.build_jobs(_args(job, run_name="r3"), "/stage")
        assert "WHITECIRCLE_API_KEY" not in other


def test_both_launchers_serve_inkling_alike():
    """``assistant_modal_app.py`` imports modal, so its constants are read off its source."""
    tree = ast.parse((REPO_ROOT / "scripts/environments/mference_assistant/assistant_modal_app.py").read_text())
    modal_values = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "").startswith("INKLING_")
    }
    shared = ("INKLING_VLLM_IMAGE", "INKLING_MODEL", "INKLING_ADAPTER", "INKLING_SERVING", "INKLING_SAMPLING")
    shared += ("INKLING_GENERAL_GEN_KWARGS", "INKLING_RECIPE", "INKLING_RECIPE_DATASET")
    for name in shared:
        assert modal_values[name] == getattr(launch, name), name


@pytest.mark.skipif(not (REPO_ROOT / ".git").exists(), reason="staging archives a git checkout; this tree has no .git")
def test_staging_copies_the_committed_tree(tmp_path):
    staged = launch.stage_code(tmp_path / "stage")
    head = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True).split()
    assert (staged / "mference_assistant" / "halo_env.py").is_file()
    assert (staged / launch.GRPO_RECIPE).is_file() and (staged / "AGENTS.md").exists()
    assert not (staged / ".git").exists() and len(head) > 100


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
