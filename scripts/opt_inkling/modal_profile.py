"""The opt-inkling work on Modal: build inkling2-mini-sft-lora-1gpu's canonical data, time the row on one B200 with
``compare.py measure``, profile a short run of it with TorchProfilerCallback, run tests in the image, and compare the
base commit with this checkout's HEAD with ``compare.py run``. Every function runs this checkout, copied over the
image's /workspace (the image's own Halo 1.3.0 is removed first); ``compare`` clones HEAD from a git bundle instead,
since the kit exports the base tree with git.

    modal run --detach scripts/opt_inkling/modal_profile.py --results <local dir>
    modal run --detach scripts/opt_inkling/modal_profile.py --stage measure --points 1024x1,4096x1
    modal run scripts/opt_inkling/modal_profile.py --stage tests --tests "pytest -m cpu tests/cpu/kernels;python x.py"
    modal run --detach scripts/opt_inkling/modal_profile.py --stage compare --points 4096x1,8192x1

Downloads, canonical data and every launch's files stay on the Modal Volume ``opt-inkling-runs``; the local
entrypoint writes the measurements, the profile summaries (never the traces), test logs and compare results under
``--results``."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import modal

ROW = "inkling2-mini-sft-lora-1gpu"
IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
# Only the local side reads the checkout; in a container this file sits alone in /root.
CHECKOUT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")
SOURCE = "/src/halo"
WORKSPACE = Path("/workspace")
VOLUME_PATH = Path("/vol")
REF_ROOT = VOLUME_PATH / "reference"
RESULTS = VOLUME_PATH / "results"
# The file whose hash shows the container runs this checkout and not the image's copy.
FINGERPRINT_FILE = "scripts/benchmarks/reference/compare.py"
BASE_COMMIT_FILE = "competition/submission.yaml"
BUNDLE = "/src/halo.bundle"

app = modal.App("opt-inkling-phase1")
volume = modal.Volume.from_name("opt-inkling-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name(os.environ.get("OPT_INKLING_HF_SECRET", "huggingface"))

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": str(VOLUME_PATH / "hf"),
            "REF_ROOT": str(REF_ROOT),
            "HALO_DATA_ROOT": str(VOLUME_PATH / "halo"),
            "TMPDIR": "/tmp",
            "PYTHONPATH": str(WORKSPACE),
            "PYTHONDONTWRITEBYTECODE": "1",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(CHECKOUT, SOURCE, copy=False, ignore=["**/.git", "**/__pycache__", "**/*.pyc", "**/.DS_Store"])
)
# HEAD's history, which holds the base commit: compare.py exports the base tree with git archive. Built and uploaded
# only for --stage compare (OPT_INKLING_COMPARE=1 in the environment of `modal run`).
_bundle = Path(tempfile.gettempdir()) / "opt-inkling-head.bundle"
WITH_BUNDLE = os.environ.get("OPT_INKLING_COMPARE") == "1"
BUNDLE_COMMIT = ""
if modal.is_local() and WITH_BUNDLE:
    BUNDLE_COMMIT = subprocess.run(
        ["git", "-C", str(CHECKOUT), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    subprocess.run(["git", "-C", str(CHECKOUT), "bundle", "create", "-q", str(_bundle), "HEAD"], check=True)
git_image = image.add_local_file(_bundle, BUNDLE, copy=False) if WITH_BUNDLE or not modal.is_local() else image
with image.imports():
    import yaml

GPU_FUNCTION = {
    "image": image,
    "gpu": "B200",
    "cpu": 16,
    "memory": 200 * 1024,
    "volumes": {str(VOLUME_PATH): volume},
    "secrets": [hf_secret],
    "timeout": 4 * 3600,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prepare_workspace(expected_fingerprint: str) -> dict:
    """Replace the image's /workspace with this checkout and check that Python imports Halo from it."""
    shutil.rmtree(WORKSPACE, ignore_errors=True)
    shutil.copytree(SOURCE, WORKSPACE, symlinks=True)
    os.chdir(WORKSPACE)
    fingerprint = _sha256(WORKSPACE / FINGERPRINT_FILE)
    if fingerprint != expected_fingerprint:
        raise SystemExit(f"/workspace/{FINGERPRINT_FILE} is {fingerprint}, the checkout's is {expected_fingerprint}")
    halo_file = subprocess.run(
        ["python", "-c", "import halo; print(halo.__file__)"], check=True, capture_output=True, text=True
    ).stdout.strip()
    if not halo_file.startswith(str(WORKSPACE)):
        raise SystemExit(f"halo imports from {halo_file}, not from {WORKSPACE}")
    for directory in (REF_ROOT, RESULTS, VOLUME_PATH / "hf"):
        directory.mkdir(parents=True, exist_ok=True)
    return {"halo_file": halo_file, "fingerprint": fingerprint}


def _row() -> dict:
    rows = yaml.safe_load((WORKSPACE / "scripts/benchmarks/reference/rows.yaml").read_text())["rows"]
    return next(row for row in rows if row["id"] == ROW)


def _host_state() -> str:
    commands = [
        "nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,clocks.max.sm --format=csv",
        "free -g | head -2",
        f"df -h {VOLUME_PATH} /tmp | cat",
        "nproc",
    ]
    return "\n".join(subprocess.run(c, shell=True, capture_output=True, text=True).stdout for c in commands)


def _tail(path: Path, lines: int = 60) -> str:
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:]) if path.exists() else f"(no {path})"


@app.function(
    image=image,
    cpu=16,
    memory=64 * 1024,
    volumes={str(VOLUME_PATH): volume},
    secrets=[hf_secret],
    timeout=3 * 3600,
)
def build_data(seqs: list[int], fingerprint: str) -> dict:
    """The row's model at its pinned revision into HF_HOME, and its canonical rows at ``seqs`` under REF_ROOT."""
    workspace = _prepare_workspace(fingerprint)
    model = _row()["model"]
    started = time.monotonic()
    subprocess.run(
        [
            "python",
            "-c",
            "import sys; from huggingface_hub import snapshot_download; "
            "print(snapshot_download(sys.argv[1], revision=sys.argv[2]))",
            model["id"],
            model["revision"],
        ],
        check=True,
    )
    download_s = time.monotonic() - started
    command = ["python", "scripts/benchmarks/reference/compare.py", "data", ROW]
    for seq in seqs:
        command += ["--seq", str(seq)]
    data = subprocess.run(command, check=True, capture_output=True, text=True)
    print(data.stdout, data.stderr)
    volume.commit()
    return {**workspace, "model_download_s": round(download_s, 1), "data": data.stdout}


@app.function(**GPU_FUNCTION)
def measure(points: list[str], warm_up: str, stamp: str, fingerprint: str) -> dict:
    """One discarded launch at ``warm_up``, then one ``compare.py measure`` launch per point, in order."""
    workspace = _prepare_workspace(fingerprint)
    host = _host_state()
    print(host)
    results = {"workspace": workspace, "host": host, "points": {}}
    for label, point in [(f"warm-up-{warm_up}", warm_up), *((p, p) for p in points)]:
        out = RESULTS / "measure" / stamp / label
        process = subprocess.run(
            ["python", "scripts/benchmarks/reference/compare.py", "measure", ROW, "--point", point, "--out", str(out)],
            capture_output=True,
            text=True,
        )
        result_file = out / "measure.json"
        entry = {
            "returncode": process.returncode,
            "stdout_tail": process.stdout[-3000:],
            "stderr_tail": process.stderr[-3000:],
        }
        if result_file.exists():
            entry["measure"] = json.loads(result_file.read_text())
        recordings = sorted(out.rglob("*.json"))
        entry["files"] = [str(path) for path in recordings]
        for path in recordings:
            if path.name != "measure.json" and path.stat().st_size < 2_000_000:
                entry.setdefault("recordings", {})[path.name] = json.loads(path.read_text())
        entry["launch_log_tail"] = _tail(out / "launch.log", 80)
        results["points"][label] = entry
        print(f"[measure] {label}: rc {process.returncode} {json.dumps(entry.get('measure', {}))[:600]}", flush=True)
        volume.commit()
    return results


def _render(row: dict, seq: int, batch: int, steps: int, output_dir: Path) -> str:
    values = {
        "REF_SEQ": seq,
        "REF_BATCH": batch,
        "REF_STEPS": steps,
        "REF_DATA": REF_ROOT / "data" / row["id"] / f"s{seq}" / "halo",
        "REF_OUTPUT_DIR": output_dir,
    }
    text = (WORKSPACE / row["config"]).read_text()
    rendered = re.sub(r"\$\{(REF_[A-Z0-9_]+)\}", lambda m: str(values[m.group(1)]), text)
    if "${REF_" in rendered:
        raise ValueError(f"unfilled placeholder in {row['config']}")
    return rendered


@app.function(**GPU_FUNCTION)
def profile(points: list[str], steps: int, stamp: str, fingerprint: str) -> dict:
    """Per point, a ``steps``-step run of the row's config with TorchProfilerCallback recording steps 3 to 5 and a CUDA
    memory history over the steps after them, then profile_summary.py over the window."""
    workspace = _prepare_workspace(fingerprint)
    row = _row()
    host = _host_state()
    print(host)
    results = {"workspace": workspace, "host": host, "points": {}}
    for point in points:
        seq, batch = (int(part) for part in point.split("x"))
        out = RESULTS / "profile" / stamp / point
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        config = out / "config.yaml"
        config.write_text(_render(row, seq, batch, steps, out / "output"))
        trace_dir = out / "trace"
        command = [
            "python",
            "scripts/training/sft.py",
            str(config),
            "--enable_torch_profiler=true",
            "--profiler_wait=1",
            "--profiler_warmup=1",
            "--profiler_active=3",
            f"--profiler_output_dir={trace_dir}",
            "--profiler_record_memory_snapshot=true",
        ]
        env = {**os.environ, **row.get("env", {}), "HF_DATASETS_CACHE": str(out / "datasets-cache")}
        log = out / "train.log"
        started = time.monotonic()
        with log.open("w") as handle:
            returncode = subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
        entry = {
            "returncode": returncode,
            "seconds": round(time.monotonic() - started, 1),
            "log_tail": _tail(log, 120),
        }
        traces = sorted(trace_dir.glob("*.trace.json.gz"))
        snapshots = sorted(trace_dir.glob("mem-*.pickle"))
        entry["artifacts"] = {p.name: p.stat().st_size for p in sorted(trace_dir.glob("*")) if p.is_file()}
        tables = sorted(trace_dir.glob("*.txt"))
        entry["tables"] = {p.name: p.read_text()[:20000] for p in tables if "stacks" not in p.name}
        if returncode == 0 and traces:
            summary_dir = out / "summary"
            summary = [
                "python",
                "scripts/opt_inkling/profile_summary.py",
                "--trace",
                str(traces[-1]),
                "--steps",
                "3",
                "--out",
                str(summary_dir),
            ]
            if snapshots:
                summary += ["--snapshot", str(snapshots[-1])]
            done = subprocess.run(summary, capture_output=True, text=True)
            entry["summary_returncode"] = done.returncode
            entry["summary_stderr"] = done.stderr[-4000:]
            if done.returncode == 0:
                entry["summary"] = json.loads((summary_dir / "summary.json").read_text())
                entry["summary_text"] = (summary_dir / "summary.txt").read_text()
        results["points"][point] = entry
        print(f"[profile] {point}: rc {returncode} in {entry['seconds']} s", flush=True)
        volume.commit()
    return results


@app.function(**GPU_FUNCTION)
def run_tests(commands: list[str], fingerprint: str) -> dict:
    """Each shell command in /workspace, in order, with its exit code and output; a failure does not stop the rest."""
    workspace = _prepare_workspace(fingerprint)
    host = _host_state()
    results = {"workspace": workspace, "host": host, "commands": []}
    for command in commands:
        started = time.monotonic()
        done = subprocess.run(["bash", "-lc", command], capture_output=True, text=True)
        entry = {
            "command": command,
            "returncode": done.returncode,
            "seconds": round(time.monotonic() - started, 1),
            "output": (done.stdout + done.stderr)[-20000:],
        }
        results["commands"].append(entry)
        print(f"[tests] rc {done.returncode} in {entry['seconds']} s: {command}", flush=True)
    return results


@app.function(**{**GPU_FUNCTION, "image": git_image, "timeout": 12 * 3600})
def compare(commit: str, points: str, repeats: int, stamp: str) -> dict:
    """``compare.py run`` of the base commit against ``commit``, cloned from the bundle into /workspace; launches an
    earlier run of the same base, head and kit finished are read back from the Volume."""
    os.chdir("/")  # the image's working directory is /workspace, removed next
    shutil.rmtree(WORKSPACE, ignore_errors=True)
    subprocess.run(["git", "clone", "-q", "--no-checkout", BUNDLE, str(WORKSPACE)], check=True)
    subprocess.run(["git", "-C", str(WORKSPACE), "checkout", "-q", "--detach", commit], check=True)
    os.chdir(WORKSPACE)
    for directory in (REF_ROOT, RESULTS, VOLUME_PATH / "hf"):
        directory.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load((WORKSPACE / BASE_COMMIT_FILE).read_text())["base_commit"]
    host = _host_state()
    print(host)
    out = RESULTS / "compare" / f"{commit[:12]}-{points.replace(',', '_')}-r{repeats}"
    command = [
        "python",
        "scripts/benchmarks/reference/compare.py",
        "run",
        ROW,
        "--base",
        base,
        "--root",
        str(REF_ROOT),
    ]
    command += ["--repeats", str(repeats), "--out", str(out)]
    if points != "all":
        command += ["--points", points]
    log = RESULTS / "compare" / f"{stamp}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        returncode = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT).returncode
    volume.commit()
    report = subprocess.run(
        ["python", "scripts/benchmarks/reference/compare.py", "report", str(out)], capture_output=True, text=True
    )
    result_file = out / "result.json"
    return {
        "commit": commit,
        "base": base,
        "host": host,
        "returncode": returncode,
        "out": str(out),
        "log_tail": _tail(log, 200),
        "report": report.stdout + report.stderr,
        "result": json.loads(result_file.read_text()) if result_file.exists() else None,
    }


@app.local_entrypoint()
def main(
    stage: str = "all",
    seqs: str = "1024,4096,8192,16384",
    points: str = "1024x1,4096x1,8192x1,16384x1",
    profile_points: str = "4096x1,8192x1",
    warm_up: str = "1024x1",
    steps: int = 6,
    results: str = "",
    tests: str = "",
    repeats: int = 3,
) -> None:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    fingerprint = _sha256(CHECKOUT / FINGERPRINT_FILE)
    commit = subprocess.run(
        ["git", "-C", str(CHECKOUT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(CHECKOUT), "status", "--porcelain"], capture_output=True, text=True
    ).stdout
    local = Path(results or CHECKOUT.parent / "opt-inkling-results") / stamp
    local.mkdir(parents=True, exist_ok=True)
    meta = {"stamp": stamp, "row": ROW, "image": IMAGE, "commit": commit, "uncommitted": dirty.splitlines()}
    (local / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[opt-inkling] {stamp} at {commit}; results in {local}")

    if stage in ("all", "data"):
        built = build_data.remote([int(s) for s in seqs.split(",")], fingerprint)
        (local / "data.json").write_text(json.dumps(built, indent=1) + "\n")
        print(built["data"])
    if stage == "tests":
        outcome = run_tests.remote([c.strip() for c in tests.split(";") if c.strip()], fingerprint)
        (local / "test-results.json").write_text(json.dumps(outcome, indent=1) + "\n")
        for entry in outcome["commands"]:
            print(
                f"===== rc {entry['returncode']} ({entry['seconds']} s): {entry['command']}\n{entry['output'][-6000:]}"
            )
        return
    if stage == "compare":
        if not WITH_BUNDLE:
            raise SystemExit("--stage compare ships HEAD as a git bundle: run it with OPT_INKLING_COMPARE=1")
        # The bundle holds the commit HEAD named when this module loaded; the working tree is never measured.
        outcome = compare.remote(BUNDLE_COMMIT, points, repeats, stamp)
        (local / "compare.json").write_text(json.dumps(outcome, indent=1) + "\n")
        if outcome["result"] is not None:
            (local / "result.json").write_text(json.dumps(outcome["result"], indent=1) + "\n")
        print(outcome["log_tail"][-8000:])
        print(outcome["report"])
        return
    calls = {}
    if stage in ("all", "measure"):
        calls["measure"] = measure.spawn(points.split(","), warm_up, stamp, fingerprint)
    if stage in ("all", "profile"):
        calls["profile"] = profile.spawn(profile_points.split(","), steps, stamp, fingerprint)
    for name, call in calls.items():
        outcome = call.get()
        (local / f"{name}.json").write_text(json.dumps(outcome, indent=1) + "\n")
        for point, entry in outcome["points"].items():
            if text := entry.get("summary_text"):
                (local / f"profile-{point}.txt").write_text(text)
            print(f"[{name}] {point}: rc {entry['returncode']}")
    print(f"[opt-inkling] done: {local}")
