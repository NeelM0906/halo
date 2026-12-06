#!/usr/bin/env python
"""Hugging Face Jobs launches for mference_assistant: the eval of a model (vLLM and the evaluator in one job), the
general lm-eval check (vLLM and lm-eval in one job), the SFT cold start, Async GRPO (a vLLM job and a trainer job
in one network group, the server released when the trainer exits), the merge of a LoRA checkpoint into a servable
model (a CPU job), and the GGUF export of a checkpoint for llama.cpp runtimes (a CPU job).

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
TOOL_PARSER = "qwen3_xml"
REASONING_PARSER = "qwen3"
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
# Every GRPO trainer joins one Ray head: two ranks each starting a local instance at once wedged one rank's
# ray.init on HF Jobs, and a local instance sizes its pool to the host as below. Ray starts a worker process a logical CPU, each with math-library pools sized to the host's
# cores: at $(nproc), 46 on rtx-pro-6000x2, they ran the container out of threads before the environment actors started.
RAY_HEAD_CPUS = 16
RAY_THREAD_ENV = "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1"
RAY_HEAD = (
    f"export {RAY_THREAD_ENV} && ray start --head --port=6379 --num-cpus={RAY_HEAD_CPUS} "
    "--include-dashboard=false --disable-usage-stats"
)
RAY_ADDRESS = "--ray_address=127.0.0.1:6379"
# Checkpoints cross buckets through the Hub API, not the /outputs mount, where a rename can strand a shard under its
# temporary name. The images' huggingface_hub predates buckets, so the CLI installs beside them.
HF_CLI = "huggingface_hub==2.5.0"
PULLED_MODEL = "/tmp/start-ckpt"
LOCAL_OUTPUT = "/tmp/run-out"
# A model-only save still writes scheduler and prefetch state, which serving and resuming the weights never read.
CHECKPOINT_EXCLUDES = ("*.pt", ".tmp*")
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
    parser.add_argument(
        "job", choices=("eval", "general", "sft", "grpo", "merge", "gguf"), help="Which launch to build."
    )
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
        "--export-flavor",
        default="cpu-upgrade",
        help="CPU flavor of the merge and GGUF export jobs; a merge of a large base needs one whose disk holds it, "
        "such as cpu-xl (default: %(default)s).",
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
        "--recipe-attention",
        action="store_true",
        help="Train on the image as built with the recipe's own attn_implementation: no flavor attention override "
        "and no Hopper Triton upgrade, which only Qwen3.5/3.6's gated-delta layers need (e.g. Gemma 4, whose "
        "512-wide global heads run SDPA).",
    )
    parser.add_argument(
        "--chat-template",
        default=TEMPLATE,
        help="Chat template the server and the trainer both render; an empty value renders the model's own "
        "(default: %(default)s).",
    )
    parser.add_argument(
        "--tool-parser", default=TOOL_PARSER, help="The server's --tool-call-parser (default: %(default)s)."
    )
    parser.add_argument(
        "--reasoning-parser",
        default=REASONING_PARSER,
        help="The server's --reasoning-parser; an empty value serves with none, as for a model that does not think "
        "(default: %(default)s).",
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
    parser.add_argument("--limit", type=int, default=0, help="Eval: score only the first N tasks; 0 = all.")
    parser.add_argument(
        "--thinking",
        choices=("on", "off", "default"),
        default="off",
        help="Thinking mode of the eval and general jobs; default sends no enable_thinking, for a template that "
        "reads none (default: off).",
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
        "--pull-model",
        default=None,
        metavar="URI",
        help="An hf://buckets/<namespace>/<bucket>/<path> checkpoint, as another account holds it, that every job "
        f"copies to {PULLED_MODEL} with the token in your SOURCE_HF_TOKEN and serves or trains in place of --model.",
    )
    parser.add_argument(
        "--publish-to",
        default=None,
        metavar="URI",
        help=f"SFT or GRPO: an hf://buckets/<namespace>/<bucket>/<run> folder. The job trains to {LOCAL_OUTPUT} on its "
        "own disk, then copies every complete checkpoint's model files to <run>/<method>/ and checks every size, "
        "whether or not training finished; a bucket outside --namespace is written with your SOURCE_HF_TOKEN. "
        "Before training, publish_preflight.py checks the token writes there and the account has room for them all.",
    )
    parser.add_argument(
        "--storage-limit-gb",
        type=float,
        default=None,
        help="With --publish-to: the private storage cap, in GB, of the account that owns its bucket.",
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
    if args.pull_model is not None and (args.job == "gguf" or not args.pull_model.startswith("hf://buckets/")):
        parser.error("--pull-model takes an hf://buckets/ checkpoint, for any job but gguf")
    if args.publish_to is not None and (
        args.job not in ("sft", "grpo") or not args.publish_to.startswith("hf://buckets/")
    ):
        parser.error("--publish-to copies a training run's checkpoints to an hf://buckets/ folder: sft or grpo only")
    if (args.publish_to is None) != (args.storage_limit_gb is None):
        parser.error("--publish-to and --storage-limit-gb go together: the preflight checks room against the cap")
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
_VERIFY_SHARDS = (
    "import json, pathlib; m = pathlib.Path('{merged}'); "
    "shards = set(json.loads((m / 'model.safetensors.index.json').read_text())['weight_map'].values()); "
    "bad = sorted(s for s in shards if not (m / s).is_file() "
    "or (m / s).stat().st_size != pathlib.Path('/tmp/merged', s).stat().st_size); "
    "assert not bad, f'shards missing or short on the bucket: {{bad}}'; print(f'{{len(shards)}} shards verified')"
)
_HF = "/tmp/hf-cli/bin/hf"
_HF_PYTHON = "/tmp/hf-cli/bin/python"
_INSTALL_HF_CLI = f"uv venv -q /tmp/hf-cli && uv pip install -q --python {_HF_PYTHON} {shlex.quote(HF_CLI)}"
_EXCLUDES = "".join(f" --exclude {shlex.quote(pattern)}" for pattern in CHECKPOINT_EXCLUDES)
# A LoRA checkpoint holds its adapter beside adapter_config.json; a full one, the shards its index names.
_VERIFY_CHECKPOINT = (
    "import json, pathlib, sys; m = pathlib.Path(sys.argv[1]); lora = (m / 'adapter_config.json').is_file(); "
    "shards = {'adapter_model.safetensors'} if lora else "
    "set(json.loads((m / 'model.safetensors.index.json').read_text())['weight_map'].values()); "
    "bad = sorted(s for s in shards if not (m / s).is_file() or not (m / s).stat().st_size); "
    "assert (lora or (m / 'config.json').is_file()) and not bad, f'{m}: config.json or shards missing: {bad}'; "
    "print(f'{m}: {len(shards)} shards')"
)
# The trainer writes trainer_state.json last, so a checkpoint without it was interrupted mid-save.
_COMPLETE_CHECKPOINTS = (
    "import pathlib, sys; done = [c for c in pathlib.Path(sys.argv[1]).glob('checkpoint-*') "
    "if (c / 'trainer_state.json').is_file()]; "
    "sys.exit('no complete checkpoint to publish') if not done else "
    "print(*sorted(done, key=lambda c: int(c.name.split('-')[1])), sep='\\n')"
)
# A second sync that would transfer nothing, sizes alone compared, shows the bucket holds every file whole.
_VERIFY_SYNC = (
    "import json, sys; rows = [json.loads(line) for line in sys.stdin if line.strip()]; "
    "summary = rows[0]['summary']; "
    "assert summary['uploads'] == summary['downloads'] == 0 and summary['skips'], f'bucket differs: {summary}'; "
    "print(f\"{summary['skips']} files verified on the bucket\")"
)
_WAIT_FOR_SERVER = (
    "import pathlib; from mference_assistant.evaluation import wait_for_endpoint; "
    "wait_for_endpoint('http://127.0.0.1:8000/v1', 1800, 'local', pathlib.Path('{exit_file}'))"
)


def _serve(args: argparse.Namespace, model: str) -> str:
    serve = (
        f"vllm serve {model} --port 8000 --enable-auto-tool-choice --tool-call-parser {shlex.quote(args.tool_parser)}"
    )
    if args.reasoning_parser:
        serve += f" --reasoning-parser {shlex.quote(args.reasoning_parser)}"
    serve += f" --max-model-len {args.max_model_len}"
    if args.chat_template:
        serve += f" --chat-template /overlay/{shlex.quote(args.chat_template)}"
    return serve + "".join(f" {shlex.join(shlex.split(chunk))}" for chunk in args.vllm_arg)


def _with_server(args: argparse.Namespace, model: str, out: str, client: str, serve_flags: str = "") -> str:
    """Serves ``model`` in the background while ``client`` runs; the subshell records the server's exit code, so a
    client that waits on ``{out}/vllm.exit`` stops the moment vLLM dies."""
    return (
        f"mkdir -p {out}; rm -f {out}/vllm.exit; "
        f"({_serve(args, model)}{serve_flags} > {out}/vllm.log 2>&1; echo $? > {out}/vllm.exit) & "
        f"server=$!; {client}; kill $server"
    )


def _pull(args: argparse.Namespace) -> str:
    """The script prefix that copies ``--pull-model`` to local disk with another account's token, or nothing."""
    if args.pull_model is None:
        return ""
    return (
        f'{_INSTALL_HF_CLI} && HF_TOKEN="$SOURCE_HF_TOKEN" {_HF} buckets sync {shlex.quote(args.pull_model)} '
        f"{PULLED_MODEL}{_EXCLUDES} --quiet && python3 -c {shlex.quote(_VERIFY_CHECKPOINT)} {PULLED_MODEL} && "
    )


def _storage_token(args: argparse.Namespace) -> str:
    """The token prefix of a command that writes to ``--publish-to``: SOURCE_HF_TOKEN outside ``--namespace``."""
    owner = args.publish_to.removeprefix("hf://buckets/").split("/")[0]
    return "" if owner == args.namespace else 'HF_TOKEN="$SOURCE_HF_TOKEN" '


def _train(args: argparse.Namespace, method: str, recipe: str, model: str, command: str) -> str:
    """``command``, which under ``--publish-to`` the preflight precedes and the copy of every complete checkpoint
    follows; the copy runs whether or not training finished, and the script exits with training's code, else the
    copy's. One group, so a failed step chained before it with ``&&`` skips training instead of falling through to it
    under ``set -e``."""
    if args.publish_to is None:
        return command
    local, dest, token = f"{LOCAL_OUTPUT}/{method}", f"{args.publish_to.rstrip('/')}/{method}", _storage_token(args)
    install = "" if args.pull_model else f"{_INSTALL_HF_CLI} && "
    checks = "".join(f" --trainer-arg {shlex.quote(assignment)}" for assignment in args.trainer_arg)
    preflight = (
        f"{token}{_HF_PYTHON} scripts/environments/mference_assistant/publish_preflight.py "
        f"--dest {shlex.quote(dest)} --model {model} --recipe {shlex.quote(recipe)}{checks}{_EXCLUDES} "
        f"--limit-gb {args.storage_limit_gb:g}"
    )
    copy = (
        f'python3 -c {shlex.quote(_VERIFY_CHECKPOINT)} "$c" && to={shlex.quote(dest)}/$(basename "$c") && '
        f'{token}{_HF} buckets sync "$c" "$to"{_EXCLUDES} --quiet && '
        f'{token}{_HF} buckets sync "$c" "$to"{_EXCLUDES} --ignore-times --dry-run | '
        f"python3 -c {shlex.quote(_VERIFY_SYNC)}"
    )
    return (
        f"{install}{preflight} && {{ rc=0; {command} || rc=$?; published=0; "
        f"saved=$(python3 -c {shlex.quote(_COMPLETE_CHECKPOINTS)} {local}) || published=$?; "
        f"for c in $saved; do {{ {copy}; }} || published=1; done; exit $(( rc ? rc : published )); }}"
    )


def _release_on_exit(url: str, attempts: int = 5) -> str:
    """Shell that, set first in a job's script, releases the hold at ``url`` however the script ends; the job keeps its
    own exit status even when no hold answers."""
    return f"trap {shlex.quote(f'python3 {HOLD_SERVER} release {url} --attempts {attempts} || true')} EXIT"


def build_jobs(args: argparse.Namespace, stage: str) -> list[list[str]]:
    """The ``hf jobs run`` command lines of the launch, in submission order."""
    out = f"/outputs/{args.run_name}"
    model = shlex.quote(PULLED_MODEL if args.pull_model else args.model)
    pull = _pull(args)
    pull_secrets = ("SOURCE_HF_TOKEN",) if args.pull_model else ()
    publish = args.job in ("sft", "grpo") and args.publish_to is not None
    trained = LOCAL_OUTPUT if publish else out
    trainer_secrets = (
        *args.secret,
        *(("SOURCE_HF_TOKEN",) if pull_secrets or (publish and _storage_token(args)) else ()),
    )
    overrides = "".join(f" {shlex.quote('--' + assignment)}" for assignment in args.trainer_arg)
    template = f" --chat_template={shlex.quote(args.chat_template)}" if args.chat_template else ""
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
        if args.limit:
            evaluate += f" --limit {args.limit}"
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
        script = pull + _with_server(args, model, out, evaluate)
        return [_job(args, f"mference-eval-{label}", VLLM_IMAGE, _shell(script), stage, secrets=pull_secrets)]
    if args.job == "merge":
        # --streaming folds the adapter into the base shard by shard: no model is loaded, so a CPU flavor's RAM holds it.
        # The merge renames each shard once written, and a rename on the bucket mount can leave the shard under its
        # temporary name, so it writes to local disk and a plain copy moves the result, checked against the index.
        # The merge reads its base from the adapter's base_model_name_or_path; a run that trained from --pull-model
        # names that copy's local path, so the same pull restores it there.
        verify = _VERIFY_SHARDS.format(merged=f"{out}/merged")
        script = (
            f"{_TO_WORKSPACE} && {pull}python scripts/after_training/merge_peft_adapters.py "
            f"--adapter_dir {shlex.quote(args.model)} "
            f"--output_dir /tmp/merged --streaming && mkdir -p {out}/merged && cp -r /tmp/merged/. {out}/merged/ && "
            f"python3 -c {shlex.quote(verify)}"
        )
        # Any Halo image runs it on a CPU; the Hopper one is as good as the other.
        return [
            _job(
                args, f"mference-merge-{label}", HOPPER_TRAINER.image, _shell(script), stage,
                secrets=pull_secrets, flavor=args.export_flavor,
            )
        ]  # fmt: skip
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
        defaults = (
            ""
            if args.thinking == "default"
            else f" --default-chat-template-kwargs "
            f"{shlex.quote(json.dumps({'enable_thinking': args.thinking == 'on', 'preserve_thinking': False}))}"
        )
        served = PULLED_MODEL if args.pull_model else args.model
        model_args = (
            f"model={served},base_url=http://127.0.0.1:8000/v1/chat/completions,num_concurrent=32,"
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
        script = f"{pull}{install} && " + _with_server(args, model, general, lm_eval, defaults)
        return [_job(args, f"mference-general-{label}", VLLM_IMAGE, _shell(script), stage, secrets=pull_secrets)]
    trainer_image = trainer_for(args.train_flavor)
    setup = f"{trainer_image.setup} && " if trainer_image.setup and not args.recipe_attention else ""
    attention = "" if args.recipe_attention else f" {trainer_image.attention}"
    if args.job == "sft":
        launcher = "python" if args.nproc == 1 else f"torchrun --nproc_per_node={args.nproc}"
        sft = (
            f"{launcher} scripts/training/sft.py {SFT_RECIPE} --model_name_or_path={model} "
            f"--output_dir={trained}/sft{template}{attention}{overrides}"
        )
        script = f"{_TO_WORKSPACE} && {pull}{setup}{BUILD_DATA} && {_train(args, 'sft', SFT_RECIPE, model, sft)}"
        return [
            _job(
                args, f"mference-sft-{label}", trainer_image.image, _shell(script), stage,
                secrets=trainer_secrets, flavor=args.train_flavor,
            )
        ]  # fmt: skip
    group = f"mference-grpo-{label}"
    server = f"{pull}python3 {HOLD_SERVER} hold --port {RELEASE_PORT} -- {_serve(args, model)} {WEIGHT_SYNC_SERVING}"
    build = BUILD_DATA if args.data == "assistant" else BUILD_MULTITASK_DATA
    release = _release_on_exit(f"http://${{HF_NETWORK_GROUP_PREFIX}}vllm:{RELEASE_PORT}")
    grpo = (
        f"torchrun --nproc_per_node={args.nproc} "
        f"scripts/environments/mference_assistant/train_assistant_grpo.py {shlex.quote(args.recipe)} "
        f"--model_name_or_path={model} --rollout_server_url=http://${{HF_NETWORK_GROUP_PREFIX}}vllm:8000 "
        f"--output_dir={trained}/grpo{template}{attention} {RAY_ADDRESS}{overrides}"
    )
    trainer = f"{release}; {_TO_WORKSPACE} && {pull}{setup}{build} && {RAY_HEAD} && {_train(args, 'grpo', args.recipe, model, grpo)}"
    return [
        _job(
            args,
            f"{group}-vllm",
            VLLM_IMAGE,
            _shell(server),
            stage,
            group=group,
            alias="vllm",
            env=SYNC_SERVER_ENV,
            secrets=pull_secrets,
        ),  # fmt: skip
        _job(
            args,
            f"{group}-trainer",
            trainer_image.image,
            _shell(trainer),
            stage,
            group=group,
            secrets=trainer_secrets,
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
