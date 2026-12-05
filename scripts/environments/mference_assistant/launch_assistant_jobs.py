#!/usr/bin/env python
"""Hugging Face Jobs launches for mference_assistant: the eval of a model (vLLM and the evaluator in one job), the
SFT cold start, Async GRPO (a vLLM job and a trainer job in one network group), and Inkling-2-Mini's offline GRPO:
its eval, the sampling of its turn-level and instruction-following groups, the White Circle term of its rows, and its
training (``inkling-*``, as ``assistant_modal_app.py`` runs them on Modal; HF Jobs has no B200, so Mini serves on an
RTX PRO 6000 and trains on an H200).

Every job runs this checkout's committed code, not the Halo the image bakes: ``git archive HEAD`` is staged into a
directory that ``hf jobs run -v`` uploads, and each job copies it over ``/workspace`` (the vLLM job reads it from
``/overlay``). Without ``--submit`` nothing is staged or sent: the commands are printed. ``--hf-dry-run`` stages the
code and asks ``hf jobs run --dry-run`` to validate each job spec without starting it.

    python scripts/environments/mference_assistant/launch_assistant_jobs.py eval --namespace <hf user>
    python scripts/environments/mference_assistant/launch_assistant_jobs.py grpo --namespace <hf user> --submit
"""

import argparse
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile

# Training runs on Blackwell: on Hopper, fla refuses Qwen3.5's gated-delta backward under the image's Triton (it
# computes wrong gradients there), and HF Jobs' one Blackwell flavor is the RTX PRO 6000, where Halo's README asks
# for SDPA attention.
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
TRAIN_ATTENTION = "--attn_implementation=sdpa"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TEMPLATE = "jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja"
DATA_DIR = "data/mference_assistant"
GRPO_RECIPE = "mference_assistant/recipes/grpo-qwen3.5-4b.yaml"
SFT_RECIPE = "mference_assistant/recipes/sft-qwen3.5-4b.yaml"
BUILD_DATA = f"python scripts/environments/mference_assistant/build_assistant_dataset.py --out {DATA_DIR}"
TOOL_SERVING = (
    "--enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 --max-model-len 32768 "
    "--chat-template /overlay/" + TEMPLATE
)
# The vLLM image bakes both in; stated anyway, as Halo's own HF Jobs recipe does, so the weight-sync routes and the
# grammar-free sampling the trainer's preflight requires never depend on the platform keeping image env.
SYNC_SERVER_ENV = ("VLLM_SERVER_DEV_MODE=1", "VLLM_ENFORCE_STRICT_TOOL_CALLING=0")
WEIGHT_SYNC_SERVING = (
    '--weight-transfer-config \'{"backend": "nccl"}\' --return-tokens-as-token-ids '
    "--logprobs-mode processed_logprobs --enable-prefix-caching"
)

# Inkling-2-Mini serves on upstream vLLM's Inkling 2 build, and a trained Mini as the release plus its attention LoRA
# (assistant_modal_app.py says why); tests/cpu/mference_assistant/test_launchers.py holds both launchers to one copy.
INKLING_VLLM_IMAGE = "vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"
INKLING_MODEL = "thinkingmachines/Inkling-2-Mini"
INKLING_ADAPTER = "tuned"
INKLING_SERVING = [
    "--reasoning-parser", "inkling", "--tool-call-parser", "inkling", "--enable-auto-tool-choice",
    "--max-model-len", "32768", "--enable-lora", "--max-lora-rank", "16", "--max-loras", "1",
]  # fmt: skip
INKLING_SAMPLING = ["--thinking", "default", "--carry-reasoning"]
INKLING_GENERAL_GEN_KWARGS = "max_gen_toks=4096"
INKLING_RECIPE = "mference_assistant/recipes/offline-grpo-inkling2-mini.yaml"
INKLING_RECIPE_DATASET = "data/offline-grpo-inkling2-mini/rows.jsonl"
# Mini at EP1 trains on any Hopper or Blackwell card that holds its 52.8 GB of bf16 weights; HF Jobs' H200 does.
INKLING_TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
LM_EVAL = "lm-eval[api,ifeval]==0.4.13"
GENERAL_TASKS = "ifeval,gsm8k_cot_llama"
# On the container's own disk: with it on the bucket mount, the evaluator never saw a server that died at startup
# write it, and waited out its whole timeout.
INKLING_EXIT_FILE = "/tmp/vllm.exit"
# The vLLM image's Inkling kernels are built for Blackwell: on an H200 its conv_mix launch finds no kernel image.
INKLING_SERVE_FLAVOR = "rtx-pro-6000"
# The White Circle term of an Inkling round's rows: the grader-scored rows in, the rows the trainer copies out. It
# waits on the API's rate limit, not on a GPU.
INKLING_WHITECIRCLE_RECIPE = "mference_assistant/recipes/whitecircle-final-reply.yaml"
INKLING_GRADER_ROWS = "data/rows-grader.jsonl"
WHITECIRCLE_FLAVOR = "cpu-upgrade"
# The inkling-eval suites that score a committed task file, as (split whose settings apply, file under the overlay).
INKLING_TASK_SUITES = {"firecrawl": ("eval-errands", "mference_assistant/sources/eval-firecrawl/eval_firecrawl.jsonl")}
JOBS = (
    "eval",
    "sft",
    "grpo",
    "inkling-eval",
    "inkling-generate",
    "inkling-generate-instructions",
    "inkling-whitecircle",
    "inkling-train",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch mference_assistant eval, SFT or GRPO on Hugging Face Jobs.")
    parser.add_argument("job", choices=JOBS, help="Which launch to build.")
    parser.add_argument("--namespace", required=True, help="Your Hugging Face user or organization.")
    parser.add_argument(
        "--bucket", default="halo-runs", help="Storage bucket mounted at /outputs (default: %(default)s)."
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3.5-4B",
        help="Hub id, or a checkpoint path under /outputs, to evaluate or start from (default: %(default)s).",
    )
    parser.add_argument(
        "--run-name", default="qwen3.5-4b-baseline", help="Folder under /outputs for this run's files."
    )
    parser.add_argument("--flavor", default="h200", help="GPU flavor of the vLLM jobs (default: %(default)s).")
    parser.add_argument(
        "--train-flavor",
        default="rtx-pro-6000",
        help="Blackwell GPU flavor of the training jobs (default: %(default)s).",
    )
    parser.add_argument("--timeout", default="4h", help="Job timeout, as hf jobs reads it (default: %(default)s).")
    parser.add_argument("--seeds", type=int, default=3, help="Eval seeds (default: %(default)s).")
    parser.add_argument("--thinking", choices=("on", "off"), default="off", help="Eval thinking mode (default: off).")
    parser.add_argument(
        "--split",
        default="eval",
        help="Held-out split the eval job scores, as evaluate_assistant.py --split takes it (default: %(default)s).",
    )
    parser.add_argument(
        "--recipe", default=GRPO_RECIPE, help="GRPO recipe the trainer job runs (default: %(default)s)."
    )
    parser.add_argument(
        "--secret",
        action="append",
        default=[],
        metavar="NAME",
        help="A secret of the SFT or GRPO trainer job, read from your environment by hf jobs (e.g. "
        "WHITECIRCLE_API_KEY); repeatable.",
    )
    parser.add_argument(
        "--trainer-arg",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="A config override for the SFT or GRPO trainer, passed as --KEY=VALUE; repeatable (e.g. max_steps=5).",
    )
    parser.add_argument(
        "--adapter",
        default="",
        help="inkling-eval / inkling-generate: an exported adapter directory under /outputs to serve as the policy.",
    )
    parser.add_argument(
        "--init-checkpoint",
        default="",
        help="inkling-train: an earlier round's checkpoint-<step> under /outputs whose adapter this round starts from.",
    )
    parser.add_argument(
        "--suites",
        default="eval,eval-errands,general",
        help="inkling-eval: the held-out splits, 'firecrawl' (the real-page errands slice) and 'general' (lm-eval) to "
        "score (default: %(default)s).",
    )
    parser.add_argument(
        "--generate-arg",
        action="append",
        default=[],
        metavar="FLAG=VALUE",
        help="inkling-generate / inkling-generate-instructions: a flag of its generator, passed as --FLAG=VALUE; "
        "repeatable (e.g. limit=1200).",
    )
    parser.add_argument(
        "--tasks-file",
        default="",
        help="inkling-generate-instructions: build_instruction_tasks.py's tasks.jsonl under /outputs.",
    )
    parser.add_argument(
        "--stage-dir", type=pathlib.Path, default=None, help="Where to stage the code; default: a temp dir."
    )
    parser.add_argument("--submit", action="store_true", help="Stage the code and submit the jobs.")
    parser.add_argument(
        "--hf-dry-run", action="store_true", help="Stage the code and validate the specs with --dry-run."
    )
    return parser.parse_args()


def _shell(script: str) -> list[str]:
    return ["bash", "-lc", f"set -euo pipefail; {script}"]


def _job(
    args,
    name: str,
    image: str,
    command: list[str],
    stage: str,
    *,
    group: str = "",
    alias: str = "",
    env: tuple[str, ...] = (),
    secrets: tuple[str, ...] = (),
    flavor: str = "",
) -> list[str]:
    spec = [
        "hf",
        "jobs",
        "run",
        "--detach",
        "--name",
        name,
        "--flavor",
        flavor or args.flavor,
        "--timeout",
        args.timeout,
    ]
    if group:
        spec += ["--network-group", group]
    if alias:
        spec += ["--network-alias", alias]
    for assignment in env:
        spec += ["-e", assignment]
    for name in secrets:
        spec += ["--secrets", name]
    spec += [
        "--secrets", "HF_TOKEN",
        "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "-e", "HF_HOME=/outputs/hf",
        "-v", f"{stage}:/overlay:ro",
        "-v", f"hf://buckets/{args.namespace}/{args.bucket}:/outputs",
        image, "--", *command,
    ]  # fmt: skip
    return spec


_TO_WORKSPACE = "cp -a /overlay/. /workspace/ && cd /workspace"


def _inkling_server(args: argparse.Namespace, out: str) -> tuple[str, str]:
    """The shell that starts vLLM on Inkling-2-Mini in the background (with ``args.adapter`` as ``INKLING_ADAPTER``),
    recording its exit code where the evaluator watches for it, and the model name to request."""
    serve = f"vllm serve {INKLING_MODEL} --port 8000 {shlex.join(INKLING_SERVING)}"
    if args.adapter:
        serve += f" --lora-modules {INKLING_ADAPTER}={shlex.quote(args.adapter)}"
    script = (
        f"mkdir -p {out}; rm -f {INKLING_EXIT_FILE}; "
        f"({serve} > {out}/vllm.log 2>&1; echo $? > {INKLING_EXIT_FILE}) & server=$!; "
    )
    return script, INKLING_ADAPTER if args.adapter else INKLING_MODEL


def _inkling_jobs(args: argparse.Namespace, stage: str, out: str, label: str) -> list[list[str]]:
    """The one job of an ``inkling-*`` launch."""
    env = "PYTHONPATH=/overlay"
    wait = f"--wait-for-server 3600 --server-exit-file {INKLING_EXIT_FILE}"
    if args.job == "inkling-train":
        # The recipe reads its dataset at a checkout-relative path, which a CLI override cannot replace; a run that
        # finds a checkpoint resumes from it, and every checkpoint without an exported adapter gets one.
        # An --init-checkpoint round resumes from the step-0 checkpoint the warm start seeds, with its step count.
        export = "scripts/environments/mference_assistant/export_inkling_adapter.py"
        overrides = "".join(f" {shlex.quote('--' + assignment)}" for assignment in args.trainer_arg)
        steps = "steps='' && "
        if args.init_checkpoint:
            steps = (
                f"steps=--max_steps=$(python scripts/environments/mference_assistant/warm_start_inkling.py "
                f"{shlex.quote(args.init_checkpoint)} {out}/grpo --rows {INKLING_RECIPE_DATASET} "
                f"--recipe {INKLING_RECIPE}) && "
            )
        script = (
            f"{_TO_WORKSPACE} && mkdir -p {pathlib.PurePosixPath(INKLING_RECIPE_DATASET).parent} && "
            f"cp {out}/data/rows.jsonl {INKLING_RECIPE_DATASET} && {steps}resume='' && "
            f"if ls {out}/grpo/checkpoint-*/trainer_state.json >/dev/null 2>&1; then "
            f"resume=--resume_from_checkpoint=true; fi && "
            f"python scripts/training/grpo/offline.py {INKLING_RECIPE} --output_dir={out}/grpo $resume $steps"
            f"{overrides} && "
            f"for ckpt in {out}/grpo/checkpoint-*; do step=${{ckpt##*-}}; "
            f"[ -e {out}/adapter-$step ] || python {export} $ckpt {out}/adapter-$step; done"
        )
        return [
            _job(args, f"mference-inkling-train-{label}", INKLING_TRAIN_IMAGE, _shell(script), stage,
                 secrets=tuple(args.secret), flavor=args.flavor),
        ]  # fmt: skip
    if args.job == "inkling-whitecircle":
        # Scored on the container's disk, then copied whole: the bucket mount takes no appends.
        script = (
            f"{_TO_WORKSPACE} && python scripts/environments/mference_assistant/score_whitecircle_rows.py "
            f"{INKLING_WHITECIRCLE_RECIPE} --input {out}/{INKLING_GRADER_ROWS} --output /tmp/rows.jsonl && "
            f"cp /tmp/rows.jsonl {out}/data/rows.jsonl"
        )
        return [
            _job(args, f"mference-inkling-whitecircle-{label}", INKLING_TRAIN_IMAGE, _shell(script), stage,
                 secrets=("WHITECIRCLE_API_KEY",), flavor=WHITECIRCLE_FLAVOR),
        ]  # fmt: skip
    server, model = _inkling_server(args, out)
    sampling = shlex.join(INKLING_SAMPLING)
    flags = " ".join(shlex.quote("--" + assignment) for assignment in args.generate_arg)
    if args.job == "inkling-generate-instructions":
        if not args.tasks_file:
            raise SystemExit("inkling-generate-instructions needs --tasks-file")
        script = (
            f"{server}{env} python3 /overlay/scripts/environments/mference_assistant/generate_instruction_grpo.py "
            f"--base-url http://127.0.0.1:8000/v1 --model {model} --out {out}/data --thinking default "
            f"--temperature 1.0 --top-p 1.0 --tasks {shlex.quote(args.tasks_file)} {wait} {flags}; kill $server"
        )
        return [
            _job(args, f"mference-inkling-gen-if-{label}", INKLING_VLLM_IMAGE, _shell(script), stage,
                 flavor=INKLING_SERVE_FLAVOR),
        ]  # fmt: skip
    if args.job == "inkling-generate":
        script = (
            f"{server}{env} python3 /overlay/scripts/environments/mference_assistant/build_assistant_dataset.py "
            f"--out /tmp/assistant-data && {env} python3 "
            f"/overlay/scripts/environments/mference_assistant/generate_offline_grpo.py --base-url "
            f"http://127.0.0.1:8000/v1 --model {model} --out {out}/data {sampling} --temperature 1.0 --top-p 1.0 "
            f"--tasks /tmp/assistant-data/train_mixed.jsonl {wait} {flags}; kill $server"
        )
        return [
            _job(args, f"mference-inkling-gen-{label}", INKLING_VLLM_IMAGE, _shell(script), stage,
                 flavor=INKLING_SERVE_FLAVOR),
        ]  # fmt: skip
    steps = []
    for suite in args.suites.split(","):
        if suite == "general":
            # Installed beside the image's torch, which lm-eval reuses; a scored suite keeps its results on a rerun.
            model_args = (
                f"model={model},base_url=http://127.0.0.1:8000/v1/chat/completions,num_concurrent=32,"
                "max_retries=5,tokenized_requests=False,timeout=600"
            )
            steps.append(
                f"ls {out}/general/*/results_*.json >/dev/null 2>&1 || "
                f"(python3 -m venv --system-site-packages /tmp/lm-eval && /tmp/lm-eval/bin/pip install -q "
                f"{shlex.quote(LM_EVAL)} && /tmp/lm-eval/bin/lm_eval --model local-chat-completions --model_args "
                f"{model_args} --tasks {GENERAL_TASKS} --apply_chat_template --fewshot_as_multiturn --output_path "
                f"{out}/general --log_samples --gen_kwargs {INKLING_GENERAL_GEN_KWARGS})"
            )
        else:
            split, tasks = INKLING_TASK_SUITES.get(suite, (suite, None))
            source = f"--split {shlex.quote(split)}" + (f" --tasks /overlay/{tasks}" if tasks else "")
            steps.append(
                f"[ -e {out}/{suite}/report.json ] || {env} python3 "
                f"/overlay/scripts/environments/mference_assistant/evaluate_assistant.py --base-url "
                f"http://127.0.0.1:8000/v1 --model {model} --out {out}/{suite} {source} "
                f"--seeds {args.seeds} --workers 32 --save-episodes {sampling} {wait}"
            )
    # Each suite runs unless scored; the first that fails ends the job rather than the next waiting on a dead server.
    script = server + " && ".join(f"{{ {step}; }}" for step in steps) + "; kill $server"
    return [
        _job(args, f"mference-inkling-eval-{label}", INKLING_VLLM_IMAGE, _shell(script), stage,
             flavor=INKLING_SERVE_FLAVOR),
    ]  # fmt: skip


def build_jobs(args: argparse.Namespace, stage: str) -> list[list[str]]:
    """The ``hf jobs run`` command lines of the launch, in submission order."""
    out = f"/outputs/{args.run_name}"
    model = shlex.quote(args.model)
    overrides = "".join(f" {shlex.quote('--' + assignment)}" for assignment in args.trainer_arg)
    # Job names and network groups take only lowercase letters, digits and dashes; run names hold dots (qwen3.5).
    label = re.sub(r"[^a-z0-9]+", "-", args.run_name.lower()).strip("-")
    if args.job.startswith("inkling-"):
        return _inkling_jobs(args, stage, out, label)
    if args.job == "eval":
        evaluate = (
            f"PYTHONPATH=/overlay python3 /overlay/scripts/environments/mference_assistant/evaluate_assistant.py "
            f"--base-url http://127.0.0.1:8000/v1 --model {model} --out {out} --split {shlex.quote(args.split)} "
            f"--seeds {args.seeds} --thinking {args.thinking} --wait-for-server 1800 "
            f"--server-exit-file {out}/vllm.exit --save-episodes"
        )
        # The subshell records the server's exit code, so the evaluator stops waiting the moment vLLM dies.
        script = (
            f"mkdir -p {out}; rm -f {out}/vllm.exit; "
            f"(vllm serve {model} --port 8000 {TOOL_SERVING} > {out}/vllm.log 2>&1; echo $? > {out}/vllm.exit) & "
            f"server=$!; {evaluate}; kill $server"
        )
        return [_job(args, f"mference-eval-{label}", VLLM_IMAGE, _shell(script), stage)]
    if args.job == "sft":
        script = (
            f"{_TO_WORKSPACE} && {BUILD_DATA} && python scripts/training/sft.py {SFT_RECIPE} "
            f"--model_name_or_path={model} --output_dir={out}/sft {TRAIN_ATTENTION}{overrides}"
        )
        return [
            _job(
                args, f"mference-sft-{label}", TRAIN_IMAGE, _shell(script), stage,
                secrets=tuple(args.secret), flavor=args.train_flavor,
            )
        ]  # fmt: skip
    group = f"mference-grpo-{label}"
    server = f"vllm serve {model} --port 8000 {TOOL_SERVING} {WEIGHT_SYNC_SERVING}"
    trainer = (
        f"{_TO_WORKSPACE} && {BUILD_DATA} && torchrun --nproc_per_node=1 "
        f"scripts/environments/mference_assistant/train_assistant_grpo.py {shlex.quote(args.recipe)} "
        f"--model_name_or_path={model} --rollout_server_url=http://${{HF_NETWORK_GROUP_PREFIX}}vllm:8000 "
        f"--output_dir={out}/grpo {TRAIN_ATTENTION}{overrides}"
    )
    return [
        _job(args, f"{group}-vllm", VLLM_IMAGE, _shell(server), stage, group=group, alias="vllm", env=SYNC_SERVER_ENV),
        _job(
            args,
            f"{group}-trainer",
            TRAIN_IMAGE,
            _shell(trainer),
            stage,
            group=group,
            secrets=tuple(args.secret),
            flavor=args.train_flavor,
        ),  # fmt: skip
    ]


def stage_code(target: pathlib.Path) -> pathlib.Path:
    """Unpacks ``git archive HEAD`` into ``target``: the committed tree only, so a job runs a commit you can name."""
    root = pathlib.Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    if subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=root).returncode != 0:
        print("warning: uncommitted changes are not staged; the jobs run HEAD", file=sys.stderr)
    target.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(["git", "archive", "HEAD"], cwd=root, check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(target)], input=archive, check=True)
    return target


def main() -> None:
    args = parse_args()
    live = args.submit or args.hf_dry_run
    stage = stage_code(args.stage_dir or pathlib.Path(tempfile.mkdtemp(prefix="mference-stage-"))) if live else None
    for command in build_jobs(args, str(stage) if stage else "<staged checkout>"):
        if args.hf_dry_run:
            command = [part if part != "--detach" else "--dry-run" for part in command]
        print(shlex.join(command))
        if live:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
