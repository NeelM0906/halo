#!/usr/bin/env python
"""Hugging Face Jobs launches for mference_assistant: the eval of a model (vLLM and the evaluator in one job), the
SFT cold start, and Async GRPO (a vLLM job and a trainer job in one network group).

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch mference_assistant eval, SFT or GRPO on Hugging Face Jobs.")
    parser.add_argument("job", choices=("eval", "sft", "grpo"), help="Which launch to build.")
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


def build_jobs(args: argparse.Namespace, stage: str) -> list[list[str]]:
    """The ``hf jobs run`` command lines of the launch, in submission order."""
    out = f"/outputs/{args.run_name}"
    model = shlex.quote(args.model)
    overrides = "".join(f" {shlex.quote('--' + assignment)}" for assignment in args.trainer_arg)
    # Job names and network groups take only lowercase letters, digits and dashes; run names hold dots (qwen3.5).
    label = re.sub(r"[^a-z0-9]+", "-", args.run_name.lower()).strip("-")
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
