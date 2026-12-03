#!/usr/bin/env python
"""Modal runs for mference_assistant: the eval of a model (vLLM in a GPU sandbox of the Halo vLLM image, the evaluator
in a plain Python function reaching it through the sandbox's tunnel), a general-ability check of the same served model
with lm-eval, the SFT cold start, a GGUF export of a trained model for llama.cpp runtimes, and the CPU gates (ruff and
the CPU tests) inside the Halo image. Every function runs this checkout, not the Halo the image bakes. Async GRPO needs a rollout server beside the trainer, which Halo has no
Modal recipe for: it runs on Hugging Face Jobs (``launch_assistant_jobs.py grpo``).

    modal run scripts/environments/mference_assistant/assistant_modal_app.py::cpu_gates
    modal run scripts/environments/mference_assistant/assistant_modal_app.py::evaluate_model --model Qwen/Qwen3.5-4B
    modal run scripts/environments/mference_assistant/assistant_modal_app.py::general_eval --model Qwen/Qwen3.5-4B
    modal run scripts/environments/mference_assistant/assistant_modal_app.py::sft --run-name qwen3.5-4b-sft
    modal run scripts/environments/mference_assistant/assistant_modal_app.py::export_gguf \
        --model /runs/<run name>/model --run-name <run name>

A checkpoint from an HF Jobs run reaches the volume with ``hf buckets sync hf://buckets/<user>/halo-runs/<run>/grpo/
checkpoint-<step> <dir> --include '*.safetensors' --include '*.json' --include '*.jinja'``, then ``modal volume put
mference-runs <dir> <run name>/model``; the GPU functions then take ``--model /runs/<run name>/model``.

Results land on the Modal Volume ``mference-runs`` (``modal volume get mference-runs <run name>``). The GPU functions
read ``HF_TOKEN`` from the Modal secret Halo's Modal guide names, ``huggingface-secret``; set ``MODAL_HF_SECRET`` to
use a secret of another name (``modal secret create huggingface-secret HF_TOKEN=hf_...`` makes one).
"""

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import threading

import modal

# The checkout this file sits in, read only where the app is launched: in the container Modal runs this file from
# /root, and the directories it adds come from the image, not from this path.
REPO = pathlib.Path(__file__).resolve().parents[3] if modal.is_local() else pathlib.Path("/workspace")
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# Training runs on Blackwell: on Hopper, fla refuses Qwen3.5's gated-delta backward under the image's Triton.
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
IGNORE = [".git", "**/__pycache__", "data", "checkpoints", "**/*.log", ".venv"]
RUNS = "/runs"
HF_SECRET = modal.Secret.from_name(os.environ.get("MODAL_HF_SECRET", "huggingface-secret"))
TEMPLATE = "jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja"
TOOL_SERVING = [
    "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3",
    "--max-model-len", "32768",
]  # fmt: skip
VLLM_PORT = 8000
LM_EVAL_VERSION = "0.4.13"
# Generative tasks only, since a chat endpoint returns no log-likelihoods: instruction following and grade-school math.
GENERAL_TASKS = "ifeval,gsm8k_cot_llama"
# llama.cpp release whose converter knows Qwen3.5 (Qwen3_5ForConditionalGeneration) and whose quantizer the export runs.
LLAMA_CPP_TAG = "b12485"
LLAMA_CPP = "/llama.cpp"
# The converter's tokenizer files. Its pinned transformers 4.x cannot read the transformers-5 tokenizer config a training
# checkpoint carries, so the export takes them from the base model, after checking that the vocabularies agree.
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja")
WEIGHT_FILES = ("*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json")
CPU_TESTS = [
    "tests/cpu/conventions",
    "tests/cpu/config/test_script_help.py",
    "tests/cpu/environments/test_mference_assistant_env.py",
    "tests/cpu/mference_assistant",
]

app = modal.App("mference-assistant")
volume = modal.Volume.from_name("mference-runs", create_if_missing=True, version=2)
train_image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{RUNS}/hf",
            "TMPDIR": "/tmp",
        }
    )
    .add_local_dir(REPO, "/workspace", copy=True, ignore=IGNORE)
)
# The gates check the checkout alone: the image's /workspace also holds the NGC base image's own files.
gates_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": "/repo", "TMPDIR": "/tmp"})
    .add_local_dir(REPO, "/repo", copy=True, ignore=IGNORE)
)
# The vLLM image runs only as a sandbox, which needs no Modal runtime inside it (the image carries none of its
# packages); the evaluator, standard library only, runs beside it on plain Python.
vllm_image = modal.Image.from_registry(VLLM_IMAGE).entrypoint([]).env({"HF_HOME": f"{RUNS}/hf"})
eval_image = modal.Image.debian_slim(python_version="3.12").add_local_dir(REPO, "/overlay", ignore=IGNORE)
gguf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "cmake", "build-essential")
    .run_commands(
        f"git clone --depth 1 --branch {LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp {LLAMA_CPP}",
        f"cmake -S {LLAMA_CPP} -B {LLAMA_CPP}/build -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF",
        f"cmake --build {LLAMA_CPP}/build --target llama-quantize -j 8",
        f"pip install -r {LLAMA_CPP}/requirements/requirements-convert_hf_to_gguf.txt",
    )
    .env({"HF_HOME": f"{RUNS}/hf"})
)
with gguf_image.imports():
    from huggingface_hub import snapshot_download
general_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"lm-eval[api,ifeval]=={LM_EVAL_VERSION}")
    .add_local_dir(REPO, "/overlay", ignore=IGNORE)
)


@app.function(image=gates_image, cpu=8.0, memory=32768, timeout=3600)
def cpu_gates() -> None:
    """ruff (format and lint) and the CPU tests this work touches, on the checkout in the Halo image; raises on the
    first failing step, so ``modal run`` fails with it."""
    os.chdir("/repo")
    for command in (
        ["ruff", "format", "--check", "."],
        ["ruff", "check", "."],
        ["pytest", "-m", "cpu", "-q", "-n", "8", *CPU_TESTS],
    ):
        print("$", " ".join(command), flush=True)
        code = subprocess.run(command).returncode
        if code:
            raise RuntimeError(f"{' '.join(command)} exited {code}")


def _record_server(server: modal.Sandbox, log: pathlib.Path, exit_file: pathlib.Path) -> None:
    """Copies the server's output to ``log``, then writes its exit code to ``exit_file``, which the evaluator watches,
    so a server that dies stops the run at once."""
    with log.open("w") as handle:
        try:
            for line in server.stdout:
                handle.write(line)
                handle.flush()
        except Exception as error:  # the stream also closes this way when the run terminates the sandbox
            handle.write(f"\n[log stream ended: {error!r}]\n")
    server.wait(raise_on_termination=False)
    exit_file.write_text(f"{server.returncode}\n")


def _serve(model: str, out: pathlib.Path, extra: tuple[str, ...] = ()) -> tuple[modal.Sandbox, str, pathlib.Path]:
    """Starts vLLM on ``model`` in an H100 sandbox with the run's chat template, tool parser and ``extra`` flags;
    returns the sandbox, its OpenAI base URL and the file its exit code lands in. The caller terminates the sandbox."""
    out.mkdir(parents=True, exist_ok=True)
    exit_file = out / "vllm.exit"
    exit_file.unlink(missing_ok=True)
    template = pathlib.Path(RUNS) / "templates" / pathlib.Path(TEMPLATE).name
    template.parent.mkdir(parents=True, exist_ok=True)
    template.write_text((pathlib.Path("/overlay") / TEMPLATE).read_text())
    volume.commit()
    serve = [
        "vllm", "serve", model, "--port", str(VLLM_PORT), *TOOL_SERVING, "--chat-template", str(template), *extra,
    ]  # fmt: skip
    server = modal.Sandbox.create(
        "bash", "-c", " ".join(serve) + " 2>&1",
        image=vllm_image, gpu="H100", volumes={RUNS: volume}, secrets=[HF_SECRET],
        encrypted_ports=[VLLM_PORT], timeout=4 * 3600,
    )  # fmt: skip
    threading.Thread(target=_record_server, args=(server, out / "vllm.log", exit_file), daemon=True).start()
    return server, server.tunnels()[VLLM_PORT].url.rstrip("/") + "/v1", exit_file


@app.function(image=eval_image, volumes={RUNS: volume}, secrets=[HF_SECRET], timeout=4 * 3600)
def evaluate_model(
    model: str = "Qwen/Qwen3.5-4B",
    run_name: str = "qwen3.5-4b-baseline",
    seeds: int = 3,
    thinking: str = "off",
    split: str = "eval",
) -> dict:
    """Serves ``model`` with vLLM in an H100 sandbox and scores it on ``split`` (``eval`` or ``eval-errands``) from
    this container; returns the report."""
    out = pathlib.Path(RUNS) / run_name
    server, base_url, exit_file = _serve(model, out)
    try:
        subprocess.run(
            [
                sys.executable,
                "/overlay/scripts/environments/mference_assistant/evaluate_assistant.py",
                "--base-url",
                base_url,
                "--model",
                model,
                "--out",
                str(out),
                "--split",
                split,
                "--seeds",
                str(seeds),
                "--thinking",
                thinking,
                "--wait-for-server",
                "1800",
                "--server-exit-file",
                str(exit_file),
                "--save-episodes",
            ],  # fmt: skip
            check=True,
            env={**os.environ, "PYTHONPATH": "/overlay"},
        )
    finally:
        server.terminate()
    volume.commit()
    return json.loads((out / "report.json").read_text())


@app.function(image=general_image, volumes={RUNS: volume}, secrets=[HF_SECRET], timeout=4 * 3600)
def general_eval(
    model: str = "Qwen/Qwen3.5-4B",
    run_name: str = "qwen3.5-4b-baseline",
    tasks: str = GENERAL_TASKS,
    limit: int = 0,
    thinking: str = "off",
) -> None:
    """lm-eval's ``tasks`` on ``model`` served as the mference eval serves it (chat template, thinking off), so a
    trained model's general ability is compared with its base under the same settings. Results land in
    ``<run name>/general``; ``limit`` scores only the first N items of each task."""
    out = pathlib.Path(RUNS) / run_name / "general"
    # lm-eval sends no chat_template_kwargs, and the template thinks unless told not to: the server sets the default.
    default = json.dumps({"enable_thinking": thinking == "on"})
    server, base_url, exit_file = _serve(model, out, ("--default-chat-template-kwargs", f"'{default}'"))
    try:
        wait = (
            "import pathlib; from mference_assistant.evaluation import wait_for_endpoint; "
            f"wait_for_endpoint({base_url!r}, 1800, 'local', pathlib.Path({str(exit_file)!r}))"
        )
        subprocess.run([sys.executable, "-c", wait], check=True, env={**os.environ, "PYTHONPATH": "/overlay"})
        model_args = (
            f"model={model},base_url={base_url}/chat/completions,num_concurrent=32,max_retries=5,"
            "tokenized_requests=False,timeout=600"
        )
        command = [
            "lm_eval", "--model", "local-chat-completions", "--model_args", model_args, "--tasks", tasks,
            "--apply_chat_template", "--fewshot_as_multiturn", "--output_path", str(out), "--log_samples",
        ]  # fmt: skip
        if limit:
            command += ["--limit", str(limit)]
        subprocess.run(command, check=True)
    finally:
        server.terminate()
        volume.commit()


@app.function(image=train_image, gpu="B200", volumes={RUNS: volume}, secrets=[HF_SECRET], timeout=8 * 3600)
def sft(model: str = "Qwen/Qwen3.5-4B", run_name: str = "qwen3.5-4b-sft") -> int:
    """Builds the dataset in the container and runs the SFT recipe; the checkpoint lands under ``<run name>/sft``."""
    os.chdir("/workspace")
    subprocess.run(
        [
            "python",
            "scripts/environments/mference_assistant/build_assistant_dataset.py",
            "--out",
            "data/mference_assistant",
        ],
        check=True,
    )
    code = subprocess.run(
        [
            "python",
            "scripts/training/sft.py",
            "mference_assistant/recipes/sft-qwen3.5-4b.yaml",
            f"--model_name_or_path={model}",
            f"--output_dir={RUNS}/{run_name}/sft",
        ]  # fmt: skip
    ).returncode
    volume.commit()
    return code


def _merge_pairs(tokenizer: dict) -> list[tuple[str, ...]]:
    return [tuple(merge.split(" ", 1)) if isinstance(merge, str) else tuple(merge) for merge in tokenizer["merges"]]


def _require_same_vocabulary(checkpoint: pathlib.Path, base: pathlib.Path) -> None:
    """Raises unless the two ``tokenizer.json`` files hold the same vocabulary and merges, and every added token of
    ``base`` sits at the same id in ``checkpoint`` (transformers 5 appends unused audio tokens past them)."""
    trained, reference = json.loads(checkpoint.read_text()), json.loads(base.read_text())
    added = {token["id"]: token["content"] for token in trained["added_tokens"]}
    missing = [token for token in reference["added_tokens"] if added.get(token["id"]) != token["content"]]
    if trained["model"]["vocab"] != reference["model"]["vocab"] or _merge_pairs(trained["model"]) != _merge_pairs(
        reference["model"]
    ):
        raise ValueError(f"{checkpoint} has another vocabulary than {base}: pass the tokenizer it was trained with")
    if missing:
        raise ValueError(f"{checkpoint} lacks {len(missing)} added tokens of {base}, first {missing[0]['content']!r}")


@app.function(image=gguf_image, volumes={RUNS: volume}, secrets=[HF_SECRET], cpu=16.0, memory=65536, timeout=2 * 3600)
def export_gguf(
    model: str = "Qwen/Qwen3.5-4B",
    run_name: str = "qwen3.5-4b-baseline",
    quant: str = "Q4_K_M",
    tokenizer_from: str = "Qwen/Qwen3.5-4B",
) -> str:
    """Converts ``model`` (a Hub id, or a checkpoint directory on the volume) to GGUF with llama.cpp's converter and
    quantizer at ``LLAMA_CPP_TAG``, the tokenizer files taken from ``tokenizer_from``; writes
    ``<run name>/gguf/<run name>-<quant>.gguf`` beside its ``.sha256`` and returns the GGUF's path. The MTP head is left
    out (``--no-mtp``), as training neither loads nor updates it. Raises if the vocabularies differ."""
    source = (
        pathlib.Path(model)
        if model.startswith("/")
        else pathlib.Path(snapshot_download(model, allow_patterns=list(WEIGHT_FILES + TOKENIZER_FILES)))
    )
    base = pathlib.Path(snapshot_download(tokenizer_from, allow_patterns=list(TOKENIZER_FILES)))
    _require_same_vocabulary(source / "tokenizer.json", base / "tokenizer.json")
    staged = pathlib.Path("/tmp/model")
    staged.mkdir()
    for path in source.iterdir():
        if any(path.match(pattern) for pattern in WEIGHT_FILES):
            (staged / path.name).symlink_to(path)
    for name in TOKENIZER_FILES:
        if (base / name).exists():
            shutil.copy(base / name, staged / name)
    full = pathlib.Path("/tmp") / f"{run_name}-BF16.gguf"
    subprocess.run(
        [sys.executable, f"{LLAMA_CPP}/convert_hf_to_gguf.py", str(staged), "--outtype", "bf16", "--no-mtp",
         "--outfile", str(full)],
        check=True,
    )  # fmt: skip
    out = pathlib.Path(RUNS) / run_name / "gguf"
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{run_name}-{quant}.gguf"
    subprocess.run([f"{LLAMA_CPP}/build/bin/llama-quantize", str(full), str(target), quant], check=True)
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        while chunk := handle.read(1 << 24):
            digest.update(chunk)
    target.with_name(target.name + ".sha256").write_text(f"{digest.hexdigest()}  {target.name}\n")
    volume.commit()
    return str(target)
