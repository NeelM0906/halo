#!/usr/bin/env python
"""The Hugging Face Jobs launches: each job runs the staged checkout over the image's code, every repository path a
command names exists, the GRPO pair shares one network group with the trainer pointed at the vLLM alias, server and
trainer render one chat template, and the staged tree is the committed one."""

import argparse
import json
import pathlib
import re
import shlex
import subprocess
import sys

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
        "hf_home": "/outputs/hf",
        "nproc": 1,
        "recipe_attention": False,
        "chat_template": launch.TEMPLATE,
        "tool_parser": launch.TOOL_PARSER,
        "reasoning_parser": launch.REASONING_PARSER,
        "limit": 0,
        "max_model_len": 32768,
        "vllm_arg": [],
        "seeds": 3,
        "thinking": "off",
        "carry_reasoning": False,
        "reasoning_effort": None,
        "max_tokens": None,
        "workers": None,
        "request_timeout": None,
        "gen_kwargs": "",
        "split": "eval",
        "tasks": None,
        "recipe": launch.GRPO_RECIPE,
        "data": "assistant",
        "secret": [],
        "trainer_arg": [],
        "pull_model": None,
        "publish_to": None,
        "storage_limit_gb": None,
        "export_flavor": "cpu-upgrade",
        "quant": "Q4_K_M",
        "tokenizer_from": "Qwen/Qwen3.5-4B",
    }
    return argparse.Namespace(**(values | overrides))


def _script(command: list[str]) -> str:
    return command[command.index("--") + 3]


QWEN36_TEMPLATE = "jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja"


@pytest.mark.parametrize("job", ["eval", "general", "sft", "grpo", "merge", "gguf"])
def test_every_job_runs_the_staged_checkout_and_names_real_paths(job):
    for command in launch.build_jobs(_args(job), "/stage"):
        assert command[:3] == ["hf", "jobs", "run"] and "/stage:/overlay:ro" in command
        assert "hf://buckets/someone/halo-runs:/outputs" in command
        script = _script(command)
        image = command[command.index("--") - 1]
        if image == launch.BLACKWELL_TRAINER.image:
            assert command[command.index("--flavor") + 1] == "rtx-pro-6000"
            assert launch.BLACKWELL_TRAINER.attention in _script(command), "the RTX PRO 6000 runs SDPA attention"
            # Only the GRPO trainer's release trap may come before the checkout copy.
            assert re.match(
                r"set -euo pipefail; (trap .* EXIT; )?cp -a /overlay/\. /workspace/ && cd /workspace", script
            )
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


@pytest.mark.parametrize("job", ["eval", "general", "sft", "grpo", "merge", "gguf"])
def test_job_names_and_groups_take_the_characters_hf_jobs_accepts(job):
    for command in launch.build_jobs(_args(job, run_name="Qwen3.5-4B_grpo.smoke"), "/stage"):
        for flag in ("--name", "--network-group"):
            if flag in command:
                assert re.fullmatch(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?", command[command.index(flag) + 1]), command
        if "/outputs/" in _script(command):
            assert "/outputs/Qwen3.5-4B_grpo.smoke" in _script(command), "the output folder keeps the run name"


def test_trainer_overrides_reach_only_the_trainer():
    server, trainer = launch.build_jobs(_args("grpo", trainer_arg=["max_steps=5", "save_steps=5"]), "/stage")
    assert _script(trainer).endswith(f"{launch.RAY_ADDRESS} --max_steps=5 --save_steps=5")
    assert launch.BLACKWELL_TRAINER.attention in _script(trainer)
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
    for flag in ("--carry-reasoning", "--reasoning-effort", "--max-tokens", "--workers", "--timeout", "--tasks"):
        assert flag not in script, f"{flag} is sent only when set, so the evaluator's own default holds"


def test_eval_scores_a_committed_task_file_from_the_overlay():
    tasks = "mference_assistant/sources/eval_firecrawl.jsonl"
    (command,) = launch.build_jobs(_args("eval", split="eval-errands", tasks=tasks), "/stage")
    evaluate = shlex.split(_script(command).split("server=$!; ")[1].split("; kill")[0])
    assert evaluate[evaluate.index("--tasks") + 1] == f"/overlay/{tasks}"
    assert evaluate[evaluate.index("--split") + 1] == "eval-errands", "the split still sets tools and turns"


def test_defaults_serve_the_qwen35_template_at_32k():
    for job in ("eval", "grpo"):
        serve = _script(launch.build_jobs(_args(job), "/stage")[0])
        assert f"--max-model-len 32768 --chat-template /overlay/{launch.TEMPLATE}" in serve
        assert launch.TEMPLATE.endswith("qwen3.5-reasoning-effort.jinja")


def test_server_and_trainer_render_one_chat_template():
    server, trainer = launch.build_jobs(_args("grpo", chat_template=QWEN36_TEMPLATE), "/stage")
    assert f"--chat-template /overlay/{QWEN36_TEMPLATE}" in _script(server)
    assert f"--chat_template={QWEN36_TEMPLATE} " in _script(trainer)
    assert "qwen3.5-reasoning-effort" not in _script(server) + _script(trainer)
    (sft,) = launch.build_jobs(_args("sft", chat_template=QWEN36_TEMPLATE), "/stage")
    assert f"--chat_template={QWEN36_TEMPLATE} " in _script(sft)


MINISTRAL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"


def test_an_empty_template_serves_and_trains_the_models_own_with_its_parsers():
    overrides = {"model": MINISTRAL, "chat_template": "", "tool_parser": "mistral", "reasoning_parser": ""}
    server, trainer = launch.build_jobs(_args("grpo", **overrides), "/stage")
    serve = shlex.split(_script(server).split(" && ")[0])
    assert serve[serve.index("--tool-call-parser") + 1] == "mistral"
    assert "--enable-auto-tool-choice" in serve
    assert "--chat-template" not in serve and "--reasoning-parser" not in serve
    assert "--chat_template" not in _script(trainer)
    assert f"--model_name_or_path={MINISTRAL} " in _script(trainer)
    for job in ("eval", "general"):
        (command,) = launch.build_jobs(_args(job, **overrides), "/stage")
        serve = shlex.split(_script(command).split(" > ")[0].split("(", 1)[1])
        assert serve[serve.index("--tool-call-parser") + 1] == "mistral"
        assert "--chat-template" not in serve and "--reasoning-parser" not in serve
    (sft,) = launch.build_jobs(_args("sft", **overrides), "/stage")
    assert "--chat_template" not in _script(sft)


def test_default_thinking_sends_no_enable_thinking():
    (general,) = launch.build_jobs(_args("general", thinking="default"), "/stage")
    assert "--default-chat-template-kwargs" not in _script(general) and "enable_thinking" not in _script(general)
    (command,) = launch.build_jobs(_args("eval", thinking="default"), "/stage")
    evaluate = shlex.split(_script(command).split("server=$!; ")[1].split("; kill")[0])
    assert evaluate[evaluate.index("--thinking") + 1] == "default"


def test_eval_limit_reaches_the_evaluator_only_when_set():
    (command,) = launch.build_jobs(_args("eval", limit=8, seeds=1), "/stage")
    evaluate = shlex.split(_script(command).split("server=$!; ")[1].split("; kill")[0])
    assert evaluate[evaluate.index("--limit") + 1] == "8" and evaluate[evaluate.index("--seeds") + 1] == "1"
    (full,) = launch.build_jobs(_args("eval"), "/stage")
    assert "--limit" not in _script(full)


def test_vllm_args_reach_every_server_and_no_trainer():
    extra = ["--moe-backend triton", "--max-num-seqs 64"]
    server, trainer = launch.build_jobs(_args("grpo", vllm_arg=extra), "/stage")
    assert _script(server).count("--moe-backend triton --max-num-seqs 64") == 1
    assert "--moe-backend" not in _script(trainer)
    for job in ("eval", "general"):
        (command,) = launch.build_jobs(_args(job, vllm_arg=extra), "/stage")
        serve = _script(command).split(" > ")[0]
        assert "vllm serve" in serve and serve.count("--moe-backend triton --max-num-seqs 64") == 1


def test_eval_passes_the_thinking_settings_through():
    (command,) = launch.build_jobs(
        _args(
            "eval", model="Qwen/Qwen3.6-35B-A3B", thinking="on", carry_reasoning=True, reasoning_effort="high",
            max_tokens=16384, workers=24, request_timeout=900.0, max_model_len=131072,
        ),
        "/stage",
    )  # fmt: skip
    evaluate = shlex.split(_script(command).split("server=$!; ")[1].split("; kill")[0])
    for flag, value in (
        ("--thinking", "on"), ("--reasoning-effort", "high"), ("--max-tokens", "16384"), ("--workers", "24"),
        ("--timeout", "900.0"), ("--model", "Qwen/Qwen3.6-35B-A3B"),
    ):  # fmt: skip
        assert evaluate[evaluate.index(flag) + 1] == value
    assert "--carry-reasoning" in evaluate
    assert "--max-model-len 131072" in _script(command)


def test_general_installs_lm_eval_before_serving_and_sets_the_thinking_default():
    (command,) = launch.build_jobs(_args("general", thinking="on", gen_kwargs="max_gen_toks=30000"), "/stage")
    script = _script(command)
    assert command[command.index("--") - 1] == launch.VLLM_IMAGE
    assert script.index(launch.LM_EVAL) < script.index("vllm serve"), "a failed install must not hold a GPU"
    serve = shlex.split(script.split(" > ")[0].split("(", 1)[1])
    defaults = serve[serve.index("--default-chat-template-kwargs") + 1]
    assert defaults == '{"enable_thinking": true, "preserve_thinking": false}'
    lm_eval = shlex.split(script.split("server=$!; ")[1].split("; kill")[0])
    tail = lm_eval[lm_eval.index("/tmp/lm-eval/bin/lm_eval") :]
    assert tail[tail.index("--tasks") + 1] == launch.GENERAL_TASKS
    assert tail[tail.index("--gen_kwargs") + 1] == "max_gen_toks=30000"
    assert tail[tail.index("--output_path") + 1] == "/outputs/baseline/general"
    assert "--server-exit-file" not in script and "/outputs/baseline/general/vllm.exit" in script
    (off,) = launch.build_jobs(_args("general"), "/stage")
    assert '"enable_thinking": false' in _script(off) and "--gen_kwargs" not in _script(off)


@pytest.mark.parametrize("job", ["sft", "grpo"])
def test_a_hopper_flavor_trains_on_the_hopper_image_with_triton_3_7_1(job):
    *_, trainer = launch.build_jobs(_args(job, train_flavor="h200"), "/stage")
    script = _script(trainer)
    assert trainer[trainer.index("--") - 1] == launch.HOPPER_TRAINER.image
    assert "--attn_implementation=flash_attention_2" in script and "--attn_implementation=sdpa" not in script
    assert script.index(launch.HOPPER_TRAINER.setup) < script.index("scripts/", script.index(launch._TO_WORKSPACE))
    _, blackwell = launch.build_jobs(_args("grpo"), "/stage")
    assert "triton" not in _script(blackwell)


@pytest.mark.parametrize("nproc, flavor", [(1, "h200"), (2, "rtx-pro-6000x2")])
def test_every_grpo_trainer_joins_one_fixed_ray_head(nproc, flavor):
    _, trainer = launch.build_jobs(_args("grpo", nproc=nproc, train_flavor=flavor), "/stage")
    script = _script(trainer)
    assert script.index(launch.RAY_HEAD) < script.index(f"torchrun --nproc_per_node={nproc}")
    assert launch.RAY_ADDRESS in script.split("train_assistant_grpo.py", 1)[1]


def test_recipe_attention_trains_on_the_image_as_built():
    for job in ("grpo", "sft"):
        *_, trainer = launch.build_jobs(_args(job, train_flavor="h200", recipe_attention=True), "/stage")
        script = _script(trainer)
        assert trainer[trainer.index("--") - 1] == launch.HOPPER_TRAINER.image
        assert "--attn_implementation" not in script, "the recipe's own attention, SDPA for Gemma 4"
        assert "triton" not in script, "the image's Triton, which its compiled kernels were built against"


def test_the_ray_head_starts_a_fixed_worker_pool_of_single_threaded_processes():
    _, trainer = launch.build_jobs(_args("grpo", nproc=2, train_flavor="rtx-pro-6000x2"), "/stage")
    head = _script(trainer).split("ray start", 1)
    assert "--num-cpus=16 " in head[1], "a pool sized to the host's cores runs the container out of threads"
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert f"{var}=1" in head[0], f"{var} reaches the Ray workers only if exported before the head starts"


def test_nproc_sets_the_trainer_process_count():
    _, trainer = launch.build_jobs(_args("grpo", nproc=4, train_flavor="rtx-pro-6000x4"), "/stage")
    assert "torchrun --nproc_per_node=4 scripts/environments/mference_assistant/train_assistant_grpo.py" in _script(
        trainer
    )
    assert trainer[trainer.index("--flavor") + 1] == "rtx-pro-6000x4"
    (sft,) = launch.build_jobs(_args("sft", nproc=2, train_flavor="rtx-pro-6000x2"), "/stage")
    assert "torchrun --nproc_per_node=2 scripts/training/sft.py" in _script(sft)
    (single,) = launch.build_jobs(_args("sft"), "/stage")
    assert "&& python scripts/training/sft.py" in _script(single)


@pytest.mark.parametrize(("nproc", "flavor"), [(2, "rtx-pro-6000"), (4, "rtx-pro-6000x2"), (0, "rtx-pro-6000x2")])
def test_nproc_past_the_flavor_gpus_is_refused(monkeypatch, nproc, flavor):
    argv = ["launch", "grpo", "--namespace", "someone", "--nproc", str(nproc), "--train-flavor", flavor]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        launch.parse_args()
    monkeypatch.setattr(sys, "argv", ["launch", "grpo", "--namespace", "someone", "--nproc", "2",
                                      "--train-flavor", "rtx-pro-6000x2"])  # fmt: skip
    assert launch.parse_args().nproc == 2


PULLED = "hf://buckets/other/halo-runs/warm-up/grpo/checkpoint-25"
PREFLIGHT = "scripts/environments/mference_assistant/publish_preflight.py"


def _bash(script: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", f"set -euo pipefail; {script}"], capture_output=True, text=True, **kwargs)


@pytest.mark.parametrize("job", ["eval", "general", "sft", "grpo"])
def test_a_pulled_checkpoint_is_copied_with_the_source_token_before_anything_reads_it(job):
    for command in launch.build_jobs(_args(job, pull_model=PULLED), "/stage"):
        script = _script(command)
        pull = script.index(f'HF_TOKEN="$SOURCE_HF_TOKEN" {launch._HF} buckets sync {PULLED} {launch.PULLED_MODEL}')
        reader = re.search(r"vllm serve|torchrun|python scripts/training", script)
        assert pull < script.index(launch._VERIFY_CHECKPOINT[:20]) < reader.start()
        assert "Qwen/Qwen3.5-4B" not in script and launch.PULLED_MODEL in script[reader.start() :]
        assert command[command.index("SOURCE_HF_TOKEN") - 1 :][:2] == ["--secrets", "SOURCE_HF_TOKEN"]
    for command in launch.build_jobs(_args(job), "/stage"):
        assert "SOURCE_HF_TOKEN" not in command and "buckets sync" not in _script(command)


MINE = "hf://buckets/someone/halo-runs/baseline"
THEIRS = "hf://buckets/other/halo-runs/phase-2"


def _publishing(job: str = "grpo", to: str = THEIRS, **overrides) -> argparse.Namespace:
    return _args(job, pull_model=PULLED, publish_to=to, storage_limit_gb=1000.0, **overrides)


@pytest.mark.parametrize("job", ["sft", "grpo"])
def test_publish_to_checks_the_bucket_after_the_pull_trains_locally_and_copies_every_checkpoint(job):
    trainer = launch.build_jobs(_publishing(job, trainer_arg=["max_steps=5"]), "/stage")[-1]
    script = _script(trainer)
    assert f"--output_dir={launch.LOCAL_OUTPUT}/{job}" in script and "--output_dir=/outputs" not in script
    pull = script.index(f"buckets sync {PULLED} {launch.PULLED_MODEL}")
    preflight = script.index(f'HF_TOKEN="$SOURCE_HF_TOKEN" {launch._HF_PYTHON} {PREFLIGHT}')
    assert pull < preflight < script.index("--model_name_or_path") < script.index('buckets sync "$c" "$to"')
    recipe = launch.SFT_RECIPE if job == "sft" else launch.GRPO_RECIPE
    assert (
        f"--dest {THEIRS}/{job} --model {launch.PULLED_MODEL} --recipe {recipe} --trainer-arg max_steps=5"
        f"{launch._EXCLUDES} --limit-gb 1000 && " in script
    )
    assert f"to={THEIRS}/{job}/$(basename" in script
    assert script.count(f'HF_TOKEN="$SOURCE_HF_TOKEN" {launch._HF} buckets sync "$c" "$to"') == 2
    assert trainer.count("SOURCE_HF_TOKEN") == 1
    (plain,) = launch.build_jobs(_args("sft"), "/stage")
    assert "--output_dir=/outputs/baseline/sft" in _script(plain) and PREFLIGHT not in _script(plain)


def test_publish_to_the_jobs_own_namespace_writes_with_the_jobs_token():
    trainer = launch.build_jobs(_args("grpo", publish_to=MINE, storage_limit_gb=100.0), "/stage")[-1]
    script = _script(trainer)
    assert "SOURCE_HF_TOKEN" not in trainer and "SOURCE_HF_TOKEN" not in script
    assert script.index(launch._INSTALL_HF_CLI) < script.index(f"{launch._HF_PYTHON} {PREFLIGHT} --dest {MINE}/grpo")


def _fake_hf(tmp_path) -> pathlib.Path:
    """An hf CLI that logs each copy and answers a dry run with a sync that would move nothing."""
    fake = tmp_path / "hf"
    fake.write_text(
        "#!/bin/bash\n"
        "if [[ \" $* \" == *' --dry-run '* ]]; then "
        'echo \'{"summary": {"uploads": 0, "downloads": 0, "skips": 3}}\'; '
        f'else echo "$3 $4" >> {tmp_path}/copied; fi\n'
    )
    fake.chmod(0o755)
    return fake


def _checkpoint(root: pathlib.Path, step: int, complete: bool = True) -> pathlib.Path:
    ckpt = root / f"checkpoint-{step}"
    ckpt.mkdir(parents=True)
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "model.safetensors"}}))
    (ckpt / "config.json").write_text("{}")
    (ckpt / "model.safetensors").write_bytes(b"x")
    if complete:
        (ckpt / "trainer_state.json").write_text("{}")
    return ckpt


def test_every_complete_checkpoint_is_copied_in_step_order(monkeypatch, tmp_path):
    monkeypatch.setattr(launch, "LOCAL_OUTPUT", str(tmp_path / "out"))
    monkeypatch.setattr(launch, "_HF", str(_fake_hf(tmp_path)))
    monkeypatch.setenv("SOURCE_HF_TOKEN", "a token")
    monkeypatch.setattr(launch, "_HF_PYTHON", "true")
    for step, complete in ((50, True), (25, True), (75, False)):
        _checkpoint(tmp_path / "out" / "grpo", step, complete)
    script = launch._train(_publishing(), "grpo", launch.GRPO_RECIPE, launch.PULLED_MODEL, "true")
    assert _bash(script).returncode == 0
    copied = (tmp_path / "copied").read_text().splitlines()
    out = tmp_path / "out" / "grpo"
    assert copied == [
        f"{out}/checkpoint-25 {THEIRS}/grpo/checkpoint-25",
        f"{out}/checkpoint-50 {THEIRS}/grpo/checkpoint-50",
    ]


@pytest.mark.parametrize(
    ("training", "saved", "code"),
    [("true", None, 1), ("true", "interrupted", 1), ("(exit 3)", None, 3), ("(exit 3)", "complete", 3)],
)
def test_a_publish_that_cannot_copy_fails_the_job_and_training_keeps_its_exit_code(
    monkeypatch, tmp_path, training, saved, code
):
    # No checkpoint, an interrupted one, or a complete one with no weights: nothing reaches the bucket.
    monkeypatch.setattr(launch, "LOCAL_OUTPUT", str(tmp_path))
    monkeypatch.setenv("SOURCE_HF_TOKEN", "a token")
    monkeypatch.setattr(launch, "_HF_PYTHON", "true")
    if saved:
        (tmp_path / "grpo" / "checkpoint-25").mkdir(parents=True)
    if saved == "complete":
        (tmp_path / "grpo" / "checkpoint-25" / "trainer_state.json").write_text("{}")
    script = launch._train(_publishing(), "grpo", launch.GRPO_RECIPE, launch.PULLED_MODEL, training)
    assert _bash(script).returncode == code


@pytest.mark.parametrize(("setup", "preflight", "code"), [("(exit 4)", "true", 4), ("true", "false", 1)])
def test_a_failed_setup_step_or_preflight_never_reaches_training(monkeypatch, tmp_path, setup, preflight, code):
    monkeypatch.setattr(launch, "LOCAL_OUTPUT", str(tmp_path))
    monkeypatch.setenv("SOURCE_HF_TOKEN", "a token")
    monkeypatch.setattr(launch, "_HF_PYTHON", preflight)
    marker = tmp_path / "trained"
    train = launch._train(_publishing(), "grpo", launch.GRPO_RECIPE, launch.PULLED_MODEL, f"touch {marker}")
    result = _bash(f"true && {setup} && {train}")
    assert result.returncode == code and not marker.exists()


def test_the_complete_checkpoints_are_those_with_their_trainer_state_in_step_order(tmp_path):
    for step, complete in ((100, True), (25, True), (125, False)):
        (tmp_path / f"checkpoint-{step}").mkdir()
        if complete:
            (tmp_path / f"checkpoint-{step}" / "trainer_state.json").write_text("{}")
    picked = _bash(f"python3 -c {shlex.quote(launch._COMPLETE_CHECKPOINTS)} {tmp_path}")
    assert picked.stdout.split() == [str(tmp_path / "checkpoint-25"), str(tmp_path / "checkpoint-100")]


def test_a_checkpoint_with_a_missing_or_empty_shard_fails_verification(tmp_path):
    index = {"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model-1.safetensors").write_bytes(b"x")
    verify = f"python3 -c {shlex.quote(launch._VERIFY_CHECKPOINT)} {tmp_path}"
    assert _bash(verify).returncode != 0
    (tmp_path / "model-2.safetensors").write_bytes(b"")
    assert _bash(verify).returncode != 0
    (tmp_path / "model-2.safetensors").write_bytes(b"x")
    assert _bash(verify).returncode == 0


def test_a_lora_checkpoint_passes_verification_only_with_a_nonempty_adapter(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    verify = f"python3 -c {shlex.quote(launch._VERIFY_CHECKPOINT)} {tmp_path}"
    assert _bash(verify).returncode != 0
    (tmp_path / "adapter_model.safetensors").write_bytes(b"")
    assert _bash(verify).returncode != 0
    (tmp_path / "adapter_model.safetensors").write_bytes(b"x")
    assert _bash(verify).returncode == 0


@pytest.mark.parametrize(
    ("summary", "verified"),
    [
        ({"uploads": 0, "downloads": 0, "deletes": 0, "skips": 9, "total_size": 0}, True),
        ({"uploads": 1, "downloads": 0, "deletes": 0, "skips": 8, "total_size": 5}, False),
        ({"uploads": 0, "downloads": 0, "deletes": 0, "skips": 0, "total_size": 0}, False),
    ],
)
def test_the_bucket_is_verified_only_when_a_size_only_sync_would_move_nothing(summary, verified):
    rows = "\n".join([json.dumps({"summary": summary}), '{"action": "skip", "path": "config.json"}'])
    result = _bash(f"python3 -c {shlex.quote(launch._VERIFY_SYNC)}", input=rows)
    assert (result.returncode == 0) is verified


@pytest.mark.parametrize(
    "extra",
    [
        ["grpo", "--pull-model", "/outputs/warm-up/grpo/checkpoint-25"],
        ["gguf", "--pull-model", PULLED],
        ["eval", "--publish-to", THEIRS, "--storage-limit-gb", "1000"],
        ["grpo", "--publish-to", "/outputs/phase-2", "--storage-limit-gb", "1000"],
        ["grpo", "--publish-to", THEIRS],
        ["grpo", "--storage-limit-gb", "1000"],
    ],
)
def test_a_pull_or_publish_outside_a_bucket_or_training_or_without_its_cap_is_refused(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["launch", extra[0], "--namespace", "someone", *extra[1:]])
    with pytest.raises(SystemExit):
        launch.parse_args()


@pytest.mark.skipif(not (REPO_ROOT / ".git").exists(), reason="staging archives a git checkout; this tree has no .git")
def test_staging_copies_the_committed_tree(tmp_path):
    staged = launch.stage_code(tmp_path / "stage")
    head = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True).split()
    assert (staged / "mference_assistant" / "halo_env.py").is_file()
    assert (staged / launch.GRPO_RECIPE).is_file() and (staged / "AGENTS.md").exists()
    assert not (staged / ".git").exists() and len(head) > 100


def test_grpo_trainer_builds_the_dataset_its_data_option_names():
    _, trainer = launch.build_jobs(_args("grpo"), "/stage")
    assert launch.BUILD_DATA in _script(trainer) and launch.BUILD_MULTITASK_DATA not in _script(trainer)
    _, trainer = launch.build_jobs(_args("grpo", data="multitask"), "/stage")
    script = _script(trainer)
    assert launch.BUILD_MULTITASK_DATA in script and launch.BUILD_DATA not in script
    assert script.index(launch.BUILD_MULTITASK_DATA) < script.index("torchrun")


@pytest.mark.parametrize("job", ["eval", "general", "sft", "grpo", "merge", "gguf"])
def test_hf_home_reaches_every_job(job):
    for command in launch.build_jobs(_args(job, hf_home="/tmp/hf"), "/stage"):
        assert "HF_HOME=/tmp/hf" in command and "HF_HOME=/outputs/hf" not in command


def test_merge_folds_a_checkpoint_into_the_run_folder_on_a_cpu_flavor():
    adapter = "/outputs/run/grpo/checkpoint-25"
    (command,) = launch.build_jobs(
        _args("merge", model=adapter, run_name="run-step25", export_flavor="cpu-xl"), "/stage"
    )
    steps = _script(command).split(" && ")
    merge = shlex.split(steps[2])
    assert merge[:2] == ["python", "scripts/after_training/merge_peft_adapters.py"]
    assert merge[merge.index("--adapter_dir") + 1] == adapter
    assert merge[merge.index("--output_dir") + 1] == "/tmp/merged", "a rename on the bucket mount can be lost"
    assert "--streaming" in merge, "an in-memory merge of a large base overflows a CPU flavor's RAM"
    assert "cp -r /tmp/merged/. /outputs/run-step25/merged/" in steps
    verify = shlex.split(steps[-1])[2]
    assert "/outputs/run-step25/merged" in verify and "weight_map" in verify, "every indexed shard is checked"
    assert command[command.index("--flavor") + 1] == "cpu-xl"
    assert "WHITECIRCLE_API_KEY" not in command


def test_merge_restores_a_pulled_base_where_the_adapter_names_it_and_merges_the_given_adapter():
    adapter = "/outputs/run/grpo/checkpoint-25"
    (command,) = launch.build_jobs(_args("merge", model=adapter, run_name="run-step25", pull_model=PULLED), "/stage")
    script = _script(command)
    pull = script.index(f'HF_TOKEN="$SOURCE_HF_TOKEN" {launch._HF} buckets sync {PULLED} {launch.PULLED_MODEL}')
    merge = script.index("merge_peft_adapters.py")
    assert pull < script.index(launch._VERIFY_CHECKPOINT[:20]) < merge
    assert shlex.split(script[merge:])[2] == adapter, "the pulled base is not the adapter"
    assert command[command.index("SOURCE_HF_TOKEN") - 1 :][:2] == ["--secrets", "SOURCE_HF_TOKEN"]


def test_gguf_exports_on_a_cpu_flavor_with_llama_cpp_at_the_modal_pin():
    (command,) = launch.build_jobs(_args("gguf", model="/outputs/run/grpo/checkpoint-75", run_name="run"), "/stage")
    assert command[command.index("--flavor") + 1] == "cpu-upgrade"
    assert command[command.index("--") - 1] == launch.GGUF_IMAGE
    script = _script(command)
    assert f"--branch {launch.LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp /llama.cpp" in script
    assert script.index("llama-quantize") < script.index("export_gguf.py"), "llama.cpp is built before the export"
    assert "--model /outputs/run/grpo/checkpoint-75 --out /outputs/run/gguf/run-Q4_K_M.gguf --quant Q4_K_M" in script
    modal_app = (REPO_ROOT / "scripts/environments/mference_assistant/assistant_modal_app.py").read_text()
    assert f'LLAMA_CPP_TAG = "{launch.LLAMA_CPP_TAG}"' in modal_app, "HF Jobs and Modal export with one llama.cpp"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
