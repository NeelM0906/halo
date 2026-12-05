#!/usr/bin/env python
"""Hugging Face Jobs launches for mference_assistant: the eval of a model (vLLM and the evaluator in one job), the
general lm-eval check (vLLM and lm-eval in one job), the SFT cold start, Async GRPO (a vLLM job and a trainer job
in one network group, the server released when the trainer exits), and the GGUF export of a checkpoint for llama.cpp runtimes (a CPU job).

Every job runs this checkout's committed code, not the Halo the image bakes: ``git archive HEAD`` is staged into a
directory that ``hf jobs run -v`` uploads, and each job copies it over ``/workspace`` (the vLLM job reads it from
``/overlay``). Without ``--submit`` nothing is staged or sent: the commands are printed. ``--hf-dry-run`` stages the
code and asks ``hf jobs run --dry-run`` to validate each job spec without starting it.

    python scripts/environments/mference_assistant/launch_assistant_jobs.py eval --namespace <hf user>
    python scripts/environments/mference_assistant/launch_assistant_jobs.py grpo --namespace <hf user> --submit
"""

import argparse
import json
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
from typing import NamedTuple


class Trainer(NamedTuple):
    image: str
    attention: str
    setup: str  # shell run before training; empty for none


# HF Jobs' one Blackwell flavor is the RTX PRO 6000, where Halo's README asks for SDPA attention.
BLACKWELL_TRAINER = Trainer("public.ecr.aws/whitecircle/halo:blackwell-1.3.0", "--attn_implementation=sdpa", "")
# fla 0.6.0 refuses Qwen3.5/3.6's gated-delta backward on Hopper under Triton < 3.7.1 (fla #640), and the Hopper image
# ships Triton 3.6.0 without tilelang. Under Triton 3.7.1 that backward matches the FP32 torch reference.
HOPPER_TRAINER = Trainer(
    "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "--attn_implementation=flash_attention_2",
    'uv pip install --system -q "triton==3.7.1"',
)
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TEMPLATE = "jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja"
DATA_DIR = "data/mference_assistant"
GRPO_RECIPE = "mference_assistant/recipes/grpo-qwen3.5-4b.yaml"
SFT_RECIPE = "mference_assistant/recipes/sft-qwen3.5-4b.yaml"
BUILD_DATA = f"python scripts/environments/mference_assistant/build_assistant_dataset.py --out {DATA_DIR}"
BUILD_MULTITASK_DATA = f"python scripts/environments/mference_assistant/build_multitask_dataset.py --out {DATA_DIR}"
TOOL_SERVING = "--enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3"
LM_EVAL = "lm-eval[api,ifeval]==0.4.13"
# llama.cpp release whose converter knows Qwen3.5 (Qwen3_5ForConditionalGeneration); assistant_modal_app.py pins the same.
LLAMA_CPP_TAG = "b12485"
GGUF_IMAGE = "python:3.12-slim-bookworm"
LLAMA_CPP_BUILD = (
    "apt-get update -qq && apt-get install -y -qq git cmake build-essential > /dev/null && "
    f"git clone -q --depth 1 --branch {LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp /llama.cpp && "
    "cmake -S /llama.cpp -B /llama.cpp/build -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF > /dev/null && "
    "cmake --build /llama.cpp/build --target llama-quantize -j $(nproc) > /dev/null && "
    "pip install -q -r /llama.cpp/requirements/requirements-convert_hf_to_gguf.txt"
)
# Generative tasks only, since a chat endpoint returns no log-likelihoods: instruction following and grade-school math.
GENERAL_TASKS = "ifeval,gsm8k_cot_llama"
# The vLLM image bakes both in; stated anyway, as Halo's own HF Jobs recipe does, so the weight-sync routes and the
# grammar-free sampling the trainer's preflight requires never depend on the platform keeping image env.
SYNC_SERVER_ENV = ("VLLM_SERVER_DEV_MODE=1", "VLLM_ENFORCE_STRICT_TOOL_CALLING=0")
# Ranks of one trainer join one Ray head: two ranks each starting a local instance at once wedged one rank's
# ray.init on HF Jobs. Actors wait on HTTP, so the logical CPU count oversubscribes the cores to place the pool.
RAY_HEAD = "ray start --head --port=6379 --num-cpus=$((4 * $(nproc))) --include-dashboard=false --disable-usage-stats"
RAY_ADDRESS = "--ray_address=127.0.0.1:6379"
# The Hub CLI that uploads a --local-output run's last checkpoint through the bucket API: the images' huggingface_hub
# predates storage buckets.
HF_CLI = "huggingface_hub==2.5.0"
HF_CLI_INSTALL = f"uv venv -q /tmp/hf-cli && uv pip install -q --python /tmp/hf-cli/bin/python {shlex.quote(HF_CLI)}"
LOCAL_GRPO_OUTPUT = "/tmp/grpo-output"
# The GRPO vLLM job serves under hold_server.py, and the trainer job releases it on exit through this port.
RELEASE_PORT = 8001
HOLD_SERVER = "/overlay/scripts/environments/mference_assistant/hold_server.py"
WEIGHT_SYNC_SERVING = (
    '--weight-transfer-config \'{"backend": "nccl"}\' --return-tokens-as-token-ids '
    "--logprobs-mode processed_logprobs --enable-prefix-caching"
)


def trainer_for(flavor: str) -> Trainer:
    """The training image, attention and setup of a GPU flavor."""
    return HOPPER_TRAINER if flavor.startswith(("h100", "h200")) else BLACKWELL_TRAINER


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch mference_assistant eval, general check, SFT or GRPO on Hugging Face Jobs."
    )
    parser.add_argument("job", choices=("eval", "general", "sft", "grpo", "gguf"), help="Which launch to build.")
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
        help="GPU flavor of the training jobs: an h100 or h200 flavor trains on the Hopper image with "
        "FlashAttention-2, any other on the Blackwell image with SDPA (default: %(default)s).",
    )
    parser.add_argument(
        "--export-flavor", default="cpu-upgrade", help="CPU flavor of the GGUF export job (default: %(default)s)."
    )
    parser.add_argument("--quant", default="Q4_K_M", help="GGUF: llama-quantize type (default: %(default)s).")
    parser.add_argument(
        "--tokenizer-from",
        default="Qwen/Qwen3.5-4B",
        help="GGUF: Hub id whose tokenizer files the converter reads (default: %(default)s).",
    )
    parser.add_argument("--timeout", default="4h", help="Job timeout, as hf jobs reads it (default: %(default)s).")
    parser.add_argument(
        "--hf-home",
        default="/outputs/hf",
        help="HF_HOME of every job: the bucket's shared cache, or a local path such as /tmp/hf, where a large model "
        "downloads from the Hub faster than the bucket mount reads it (default: %(default)s).",
    )
    parser.add_argument(
        "--nproc",
        type=int,
        default=1,
        help="Training processes, one per GPU of --train-flavor (default: %(default)s).",
    )
    parser.add_argument(
        "--chat-template",
        default=TEMPLATE,
        help="Chat template the server and the trainer both render (default: %(default)s).",
    )
    parser.add_argument(
        "--max-model-len", type=int, default=32768, help="The server's context length (default: %(default)s)."
    )
    parser.add_argument(
        "--vllm-arg",
        action="append",
        default=[],
        metavar="ARGS",
        help="Extra vllm serve arguments, split as a shell would (e.g. '--moe-backend triton'); repeatable.",
    )
    parser.add_argument("--seeds", type=int, default=3, help="Eval seeds (default: %(default)s).")
    parser.add_argument(
        "--thinking",
        choices=("on", "off"),
        default="off",
        help="Thinking mode of the eval and general jobs (default: off).",
    )
    parser.add_argument(
        "--carry-reasoning", action="store_true", help="Eval: send each turn's reasoning back in the history."
    )
    parser.add_argument("--reasoning-effort", default=None, help="Eval: send reasoning_effort (e.g. low) when set.")
    parser.add_argument(
        "--max-tokens", type=int, default=None, help="Eval: completion cap per turn (default: the evaluator's)."
    )
    parser.add_argument(
        "--workers", type=int, default=None, help="Eval: episodes in flight (default: the evaluator's)."
    )
    parser.add_argument(
        "--request-timeout", type=float, default=None, help="Eval: seconds per request (default: the evaluator's)."
    )
    parser.add_argument(
        "--gen-kwargs",
        default="",
        help="General: lm-eval --gen_kwargs, e.g. max_gen_toks=30000 for a thinking model (default: the tasks' own).",
    )
    parser.add_argument(
        "--split",
        default="eval",
        help="Held-out split the eval job scores, as evaluate_assistant.py --split takes it (default: %(default)s).",
    )
    parser.add_argument(
        "--tasks",
        default=None,
        help="Eval: a committed JSONL of task rows (repo-relative) to score instead of rebuilding --split, which still "
        "sets the tools and the turn budget; e.g. a build_firecrawl_split.py slice.",
    )
    parser.add_argument(
        "--recipe", default=GRPO_RECIPE, help="GRPO recipe the trainer job runs (default: %(default)s)."
    )
    parser.add_argument(
        "--data",
        choices=("assistant", "multitask"),
        default="assistant",
        help="GRPO: the dataset the trainer job builds, the assistant rows (build_assistant_dataset.py) or the "
        "multi-task mix (build_multitask_dataset.py) (default: %(default)s).",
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
        "--local-output",
        nargs="?",
        const=LOCAL_GRPO_OUTPUT,
        default=None,
        metavar="DIR",
        help="GRPO: write checkpoints to DIR on the trainer's own disk (given bare: %(const)s) and, after training, "
        "upload only the last one and the completion logs to the bucket through the Hub API, then check every file's "
        "size there; the bucket mount can drop a large write (a full private storage quota) while the trainer logs "
        "the save.",
    )
    parser.add_argument(
        "--stage-dir", type=pathlib.Path, default=None, help="Where to stage the code; default: a temp dir."
    )
    parser.add_argument("--submit", action="store_true", help="Stage the code and submit the jobs.")
    parser.add_argument(
        "--hf-dry-run", action="store_true", help="Stage the code and validate the specs with --dry-run."
    )
    args = parser.parse_args()
    gpus = re.search(r"x(\d+)$", args.train_flavor)
    if not 1 <= args.nproc <= (int(gpus.group(1)) if gpus else 1):
        parser.error(f"--nproc {args.nproc} does not fit --train-flavor {args.train_flavor}: one process per GPU")
    return args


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
        "-e", f"HF_HOME={args.hf_home}",
        "-v", f"{stage}:/overlay:ro",
        "-v", f"hf://buckets/{args.namespace}/{args.bucket}:/outputs",
        image, "--", *command,
    ]  # fmt: skip
    return spec


_TO_WORKSPACE = "cp -a /overlay/. /workspace/ && cd /workspace"
_WAIT_FOR_SERVER = (
    "import pathlib; from mference_assistant.evaluation import wait_for_endpoint; "
    "wait_for_endpoint('http://127.0.0.1:8000/v1', 1800, 'local', pathlib.Path('{exit_file}'))"
)


def _serve(args: argparse.Namespace, model: str) -> str:
    extra = "".join(f" {shlex.join(shlex.split(chunk))}" for chunk in args.vllm_arg)
    return (
        f"vllm serve {model} --port 8000 {TOOL_SERVING} --max-model-len {args.max_model_len} "
        f"--chat-template /overlay/{shlex.quote(args.chat_template)}{extra}"
    )


def _with_server(args: argparse.Namespace, model: str, out: str, client: str, serve_flags: str = "") -> str:
    """Serves ``model`` in the background while ``client`` runs; the subshell records the server's exit code, so a
    client that waits on ``{out}/vllm.exit`` stops the moment vLLM dies."""
    return (
        f"mkdir -p {out}; rm -f {out}/vllm.exit; "
        f"({_serve(args, model)}{serve_flags} > {out}/vllm.log 2>&1; echo $? > {out}/vllm.exit) & "
        f"server=$!; {client}; kill $server"
    )


def _upload_last_checkpoint(args: argparse.Namespace) -> str:
    """Shell that copies the highest-numbered checkpoint of ``--local-output``, then its completion logs, to the run's
    folder in the bucket, and fails unless the bucket holds exactly the checkpoint's files at their sizes."""
    local = shlex.quote(args.local_output)
    bucket = f"{args.namespace}/{args.bucket}"
    run = f"{args.run_name}/grpo"
    return (
        f'last=$(ls -d {local}/checkpoint-* | sort -V | tail -1) && name=$(basename "$last") && '
        f'/tmp/hf-cli/bin/hf buckets sync "$last" "hf://buckets/{bucket}/{run}/$name" && '
        f'/tmp/hf-cli/bin/hf buckets ls "{bucket}/{run}/$name" -R --json > /tmp/checkpoint-listing.json && '
        "python scripts/environments/mference_assistant/verify_bucket_copy.py "
        f'"$last" /tmp/checkpoint-listing.json "{run}/$name" && '
        f'/tmp/hf-cli/bin/hf buckets sync {local}/completions "hf://buckets/{bucket}/{run}/completions"'
    )


def _release_on_exit(url: str, attempts: int = 5) -> str:
    """Shell that, set first in a job's script, releases the hold at ``url`` however the script ends; the job keeps its
    own exit status even when no hold answers."""
    return f"trap {shlex.quote(f'python3 {HOLD_SERVER} release {url} --attempts {attempts} || true')} EXIT"


def build_jobs(args: argparse.Namespace, stage: str) -> list[list[str]]:
    """The ``hf jobs run`` command lines of the launch, in submission order."""
    out = f"/outputs/{args.run_name}"
    model = shlex.quote(args.model)
    overrides = "".join(f" {shlex.quote('--' + assignment)}" for assignment in args.trainer_arg)
    template = f"--chat_template={shlex.quote(args.chat_template)}"
    # Job names and network groups take only lowercase letters, digits and dashes; run names hold dots (qwen3.5).
    label = re.sub(r"[^a-z0-9]+", "-", args.run_name.lower()).strip("-")
    if args.job == "eval":
        evaluate = (
            f"PYTHONPATH=/overlay python3 /overlay/scripts/environments/mference_assistant/evaluate_assistant.py "
            f"--base-url http://127.0.0.1:8000/v1 --model {model} --out {out} --split {shlex.quote(args.split)} "
            f"--seeds {args.seeds} --thinking {args.thinking} --wait-for-server 1800 "
            f"--server-exit-file {out}/vllm.exit --save-episodes"
        )
        if args.tasks:
            evaluate += f" --tasks /overlay/{shlex.quote(args.tasks)}"
        if args.carry_reasoning:
            evaluate += " --carry-reasoning"
        for flag, value in (
            ("--reasoning-effort", args.reasoning_effort),
            ("--max-tokens", args.max_tokens),
            ("--workers", args.workers),
            ("--timeout", args.request_timeout),
        ):
            if value is not None:
                evaluate += f" {flag} {shlex.quote(str(value))}"
        script = _with_server(args, model, out, evaluate)
        return [_job(args, f"mference-eval-{label}", VLLM_IMAGE, _shell(script), stage)]
    if args.job == "gguf":
        export = (
            "python /overlay/scripts/environments/mference_assistant/export_gguf.py "
            f"--model {model} --out {out}/gguf/{shlex.quote(f'{args.run_name}-{args.quant}.gguf')} "
            f"--quant {shlex.quote(args.quant)} --tokenizer-from {shlex.quote(args.tokenizer_from)} --llama-cpp /llama.cpp"
        )
        script = f"{LLAMA_CPP_BUILD} && {export}"
        return [_job(args, f"mference-gguf-{label}", GGUF_IMAGE, _shell(script), stage, flavor=args.export_flavor)]
    if args.job == "general":
        general = f"{out}/general"
        # lm-eval sends no chat_template_kwargs, so the server's defaults set the thinking mode; its few-shot turns
        # carry no reasoning, which the effort templates render as no block only under preserve_thinking: false.
        defaults = json.dumps({"enable_thinking": args.thinking == "on", "preserve_thinking": False})
        model_args = (
            f"model={args.model},base_url=http://127.0.0.1:8000/v1/chat/completions,num_concurrent=32,"
            "max_retries=5,tokenized_requests=False,timeout=3600"
        )
        wait = _WAIT_FOR_SERVER.format(exit_file=f"{general}/vllm.exit")
        lm_eval = (
            f"PYTHONPATH=/overlay python3 -c {shlex.quote(wait)}; "
            f"/tmp/lm-eval/bin/lm_eval --model local-chat-completions --model_args {shlex.quote(model_args)} "
            f"--tasks {GENERAL_TASKS} --apply_chat_template --fewshot_as_multiturn --output_path {general} "
            "--log_samples"
        )
        if args.gen_kwargs:
            lm_eval += f" --gen_kwargs {shlex.quote(args.gen_kwargs)}"
        # lm-eval goes into its own environment over the image's, installed before the GPU serves: a failed install
        # stops the job at once, and the server's packages stay as the image built them.
        install = (
            "uv venv -q --system-site-packages /tmp/lm-eval && "
            f"uv pip install -q --python /tmp/lm-eval/bin/python {shlex.quote(LM_EVAL)}"
        )
        script = f"{install} && " + _with_server(
            args, model, general, lm_eval, f" --default-chat-template-kwargs {shlex.quote(defaults)}"
        )
        return [_job(args, f"mference-general-{label}", VLLM_IMAGE, _shell(script), stage)]
    trainer_image = trainer_for(args.train_flavor)
    setup = f"{trainer_image.setup} && " if trainer_image.setup else ""
    if args.job == "sft":
        launcher = "python" if args.nproc == 1 else f"torchrun --nproc_per_node={args.nproc}"
        script = (
            f"{_TO_WORKSPACE} && {setup}{BUILD_DATA} && {launcher} scripts/training/sft.py {SFT_RECIPE} "
            f"--model_name_or_path={model} --output_dir={out}/sft {template} {trainer_image.attention}{overrides}"
        )
        return [
            _job(
                args, f"mference-sft-{label}", trainer_image.image, _shell(script), stage,
                secrets=tuple(args.secret), flavor=args.train_flavor,
            )
        ]  # fmt: skip
    group = f"mference-grpo-{label}"
    server = f"python3 {HOLD_SERVER} hold --port {RELEASE_PORT} -- {_serve(args, model)} {WEIGHT_SYNC_SERVING}"
    build = BUILD_DATA if args.data == "assistant" else BUILD_MULTITASK_DATA
    ray = (f"{RAY_HEAD} && ", f" {RAY_ADDRESS}") if args.nproc > 1 else ("", "")
    output_dir = shlex.quote(args.local_output) if args.local_output else f"{out}/grpo"
    release = _release_on_exit(f"http://${{HF_NETWORK_GROUP_PREFIX}}vllm:{RELEASE_PORT}")
    trainer = (
        f"{release}; {_TO_WORKSPACE} && {setup}{HF_CLI_INSTALL + ' && ' if args.local_output else ''}{build} && "
        f"{ray[0]}torchrun --nproc_per_node={args.nproc} "
        f"scripts/environments/mference_assistant/train_assistant_grpo.py {shlex.quote(args.recipe)} "
        f"--model_name_or_path={model} --rollout_server_url=http://${{HF_NETWORK_GROUP_PREFIX}}vllm:8000 "
        f"--output_dir={output_dir} {template} {trainer_image.attention}{ray[1]}{overrides}"
    )
    if args.local_output:
        trainer += f" && {_upload_last_checkpoint(args)}"
    return [
        _job(args, f"{group}-vllm", VLLM_IMAGE, _shell(server), stage, group=group, alias="vllm", env=SYNC_SERVER_ENV),
        _job(
            args,
            f"{group}-trainer",
            trainer_image.image,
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
