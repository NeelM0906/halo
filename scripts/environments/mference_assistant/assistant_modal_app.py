#!/usr/bin/env python
"""Modal runs for mference_assistant: the eval of a model (vLLM and the evaluator in one GPU container), the SFT cold
start, and the CPU gates (ruff and the CPU tests) inside the Halo image. Every function runs this checkout, added
over ``/workspace`` (``/overlay`` in the vLLM image), not the Halo the image bakes. Async GRPO needs a rollout server
beside the trainer, which Halo has no Modal recipe for: it runs on Hugging Face Jobs (``launch_assistant_jobs.py grpo``).

    modal run scripts/environments/mference_assistant/assistant_modal_app.py::cpu_gates
    modal run scripts/environments/mference_assistant/assistant_modal_app.py::evaluate_model --model Qwen/Qwen3.5-4B
    modal run scripts/environments/mference_assistant/assistant_modal_app.py::sft --run-name qwen3.5-4b-sft

Results land on the Modal Volume ``mference-runs`` (``modal volume get mference-runs <run name>``). The GPU functions
read ``HF_TOKEN`` from the Modal secret Halo's Modal guide names, ``huggingface-secret``; set ``MODAL_HF_SECRET`` to
use a secret of another name (``modal secret create huggingface-secret HF_TOKEN=hf_...`` makes one).
"""

import json
import os
import pathlib
import subprocess
import sys
import threading

import modal

# The checkout this file sits in, read only where the app is launched: in the container Modal runs this file from
# /root, and the directories it adds come from the image, not from this path.
REPO = pathlib.Path(__file__).resolve().parents[3] if modal.is_local() else pathlib.Path("/workspace")
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
IGNORE = [".git", "**/__pycache__", "data", "checkpoints", "**/*.log", ".venv"]
RUNS = "/runs"
HF_SECRET = modal.Secret.from_name(os.environ.get("MODAL_HF_SECRET", "huggingface-secret"))
TOOL_SERVING = [
    "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3",
    "--max-model-len", "32768", "--chat-template", "/overlay/jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja",
]  # fmt: skip
CPU_TESTS = [
    "tests/cpu/conventions",
    "tests/cpu/config/test_script_help.py",
    "tests/cpu/environments/test_mference_assistant_env.py",
    "tests/cpu/mference_assistant",
]

app = modal.App("mference-assistant")
volume = modal.Volume.from_name("mference-runs", create_if_missing=True, version=2)
halo_image = (
    modal.Image.from_registry(HALO_IMAGE)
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
# The vLLM image's interpreter is python3 (3.12, with its packages); Modal's runtime starts ``python``.
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .env({"HF_HOME": f"{RUNS}/hf"})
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


@app.function(image=vllm_image, gpu="H100", volumes={RUNS: volume}, secrets=[HF_SECRET], timeout=4 * 3600)
def evaluate_model(
    model: str = "Qwen/Qwen3.5-4B", run_name: str = "qwen3.5-4b-baseline", seeds: int = 3, thinking: str = "off"
) -> dict:
    """Serves ``model`` with vLLM in this container and scores it; returns the report."""
    out = pathlib.Path(RUNS) / run_name
    out.mkdir(parents=True, exist_ok=True)
    exit_file = out / "vllm.exit"
    exit_file.unlink(missing_ok=True)
    with (out / "vllm.log").open("w") as log:
        server = subprocess.Popen(
            ["vllm", "serve", model, "--port", "8000", *TOOL_SERVING], stdout=log, stderr=subprocess.STDOUT
        )
        # Records the server's exit code, so the evaluator stops waiting the moment vLLM dies.
        threading.Thread(target=lambda: exit_file.write_text(f"{server.wait()}\n"), daemon=True).start()
        try:
            subprocess.run(
                [
                    sys.executable,
                    "/overlay/scripts/environments/mference_assistant/evaluate_assistant.py",
                    "--base-url",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    model,
                    "--out",
                    str(out),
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
            server.wait(timeout=120)
    volume.commit()
    return json.loads((out / "report.json").read_text())


@app.function(image=halo_image, gpu="H200", volumes={RUNS: volume}, secrets=[HF_SECRET], timeout=8 * 3600)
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
