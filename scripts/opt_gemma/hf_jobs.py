"""The opt-gemma work on Hugging Face Jobs, 2x H200: profile and time gemma4-26b-a4b-sft-ep2 at chosen points, run
test commands in the image over HEAD, or compare the base commit with HEAD through ``compare.py run`` or, as a
``preview`` at 1 or 2 repeats, through the competition tip's ``relaxed_repeats.py``. A job clones
HEAD from a git bundle mounted read-only at /overlay over the image's /workspace, so it runs a commit you can name and
the kit can export the base tree with git. The model, the data and every launch's files stay on the job's own disk;
results go to the bucket, which this script syncs down once the job ends.

    python3 scripts/opt_gemma/hf_jobs.py phase1 --points 4096x1,8192x1 --probe 16384x1
    python3 scripts/opt_gemma/hf_jobs.py hosttime --points 1024x1,1024x5,2048x1
    python3 scripts/opt_gemma/hf_jobs.py tests --tests "pytest -m cpu tests/cpu/kernels;python x.py"
    python3 scripts/opt_gemma/hf_jobs.py compare --points 4096x1,8192x1 --repeats 3
    python3 scripts/opt_gemma/hf_jobs.py preview --points all --repeats 1
    python3 scripts/opt_gemma/hf_jobs.py bench --flavor h200

Uses the local ``hf`` CLI's login for the job and the bucket; ``--dry-run`` prints the job spec and submits nothing."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROW = "gemma4-26b-a4b-sft-ep2"
NPROC = 2
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
FLAVOR = "h200x2"
CHECKOUT = Path(__file__).resolve().parents[2]
BASE_COMMIT_FILE = "competition/submission.yaml"
ROWS_FILE = "scripts/benchmarks/reference/rows.yaml"
# The tip's copy, staged outside the checkout: one inside it would change the head state the kit records.
RELAXED_REPEATS = "competition/relaxed_repeats.py"
# The job's own disk: its container storage, deleted when the job ends.
SCRATCH = "/scratch"
REF_ROOT = f"{SCRATCH}/reference"
# Steps of a profiled run, and the profiler's window inside it.
PROFILE_STEPS, PROFILE_WAIT, PROFILE_WARMUP, PROFILE_ACTIVE = 8, 3, 1, 2
# Steps of a host-timing run: four warm-up steps, then alternating blocks of four uncached and four cached.
HOST_TIMING_STEPS = 36


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(CHECKOUT), *args], check=True, capture_output=True, text=True).stdout


def _base_commit() -> str:
    text = (CHECKOUT / BASE_COMMIT_FILE).read_text()
    return re.search(r'^base_commit: "([0-9a-f]{40})"$', text, re.MULTILINE).group(1)


def _row_block() -> str:
    return _git("show", f"HEAD:{ROWS_FILE}").split(f"- id: {ROW}\n", 1)[1].split("\n  - id:", 1)[0]


def _row_model() -> tuple[str, str]:
    """The row's model id and revision, read from rows.yaml as text: this host has no PyYAML."""
    found = re.search(r"model: \{id: ([^,]+), revision: ([0-9a-f]+)\}", _row_block())
    return found.group(1), found.group(2)


def _stage(commit: str) -> Path:
    """A directory holding HEAD's history as one bundle, which the job mounts at /overlay."""
    stage = Path(tempfile.mkdtemp(prefix="opt-gemma-hf-"))
    _git("bundle", "create", "-q", str(stage / "checkout.bundle"), "HEAD")
    (stage / "commit").write_text(commit + "\n")
    return stage


def _prologue(commit: str) -> str:
    """Replace the image's /workspace with ``commit`` and check that Python imports Halo from it."""
    return (
        f"mkdir -p {SCRATCH}/tmp && cd / && rm -rf /workspace && "
        "git clone -q --no-checkout /overlay/checkout.bundle /workspace && "
        f"git -C /workspace checkout -q --detach {commit} && cd /workspace && "
        "python -c 'import halo; assert halo.__file__.startswith(\"/workspace/\"), halo.__file__' && "
        "( nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv || true ) && df -h / | tail -1 && "
        "free -g | head -2"
    )


def _download() -> str:
    model, revision = _row_model()
    return (
        "python -c 'import sys; from huggingface_hub import snapshot_download; "
        "print(snapshot_download(sys.argv[1], revision=sys.argv[2]))' " + shlex.join([model, revision])
    )


def _step(results: str, name: str, command: str) -> str:
    """``command`` with its output in ``<results>/<name>.log``; the job goes on when it fails."""
    return (
        f"echo {shlex.quote(f'===== {name}: {command[:200]}')}; date -u +%T; "
        f'( {command} ) > {results}/{name}.log 2>&1; echo "===== {name} exit $?"; date -u +%T; '
        f"tail -5 {results}/{name}.log"
    )


def _render_config(stage: Path, name: str, seq: int, batch: int, steps: int, output: str) -> None:
    """The row's config at one point, rendered as the kit renders it at the job's paths, into the stage."""
    config = re.search(r"\n    config: (\S+)\n", _row_block()).group(1)
    values = {
        "REF_SEQ": str(seq),
        "REF_BATCH": str(batch),
        "REF_STEPS": str(steps),
        "REF_DATA": f"{REF_ROOT}/data/{ROW}/s{seq}/halo",
        "REF_OUTPUT_DIR": output,
    }
    rendered = re.sub(r"\$\{(REF_[A-Z0-9_]+)\}", lambda m: values[m.group(1)], _git("show", f"HEAD:{config}"))
    if "${REF_" in rendered:
        raise SystemExit(f"unfilled placeholder in {config}")
    (stage / name).write_text(rendered)


def _profile(results: str, seq: int) -> str:
    """A short run with TorchProfilerCallback and a CUDA memory snapshot on rank 0, then its summary."""
    _, revision = _row_model()
    trace = f"{SCRATCH}/profile/{seq}/trace"
    train = (
        f"torchrun --nproc_per_node={NPROC} --master_addr=127.0.0.1 --master_port=29511 scripts/training/sft.py "
        f"/overlay/profile-{seq}.yaml --model_revision={revision} --enable_torch_profiler=true "
        f"--profiler_wait={PROFILE_WAIT} --profiler_warmup={PROFILE_WARMUP} --profiler_active={PROFILE_ACTIVE} "
        f"--profiler_record_memory_snapshot=true --profiler_output_dir={trace}"
    )
    summary = (
        f"python scripts/opt_gemma/profile_summary.py --trace $(ls {trace}/*.trace.json.gz | tail -1) "
        f"--snapshot $(ls {trace}/mem-*.pickle | tail -1) --steps {PROFILE_ACTIVE} --out {results}/summary-{seq}"
    )
    keep = f"mkdir -p {results}/trace-{seq} && cp {trace}/*.trace.json.gz {trace}/mem-*.pickle {results}/trace-{seq}/"
    return "; ".join(
        [_step(results, f"profile-{seq}", train), _step(results, f"summary-{seq}", summary), f"{keep} || true"]
    )


def _measure(results: str, point: str) -> str:
    out = f"{SCRATCH}/measure/{point}"
    command = (
        f"python scripts/benchmarks/reference/compare.py measure {ROW} --point {point} --root {REF_ROOT} --out {out}"
    )
    keep = f"cp {out}/measure.json {results}/measure-{point}.json; cp {out}/launch.log {results}/launch-{point}.log"
    return f"{_step(results, f'measure-{point}', command)}; {keep} 2>/dev/null || true"


def _phase1_script(stage: Path, points: list[str], probes: list[str], results: str) -> str:
    """Data, then per point a profiled run (which also warms the kernel caches) and a kit ``measure``; a point that
    does not fit stops its own profile; each probe is one ``measure`` to see whether it fits; last the head-loss
    microbenchmark."""
    seqs = sorted({int(p.split("x")[0]) for p in points + probes})
    for seq in sorted({int(p.split("x")[0]) for p in points}):
        _render_config(stage, f"profile-{seq}.yaml", seq, 1, PROFILE_STEPS, f"{SCRATCH}/profile/{seq}/output")
    data = f"python scripts/benchmarks/reference/compare.py data {ROW} --root {REF_ROOT} " + " ".join(
        f"--seq {s}" for s in seqs
    )
    steps = [f"mkdir -p {results}", _step(results, "download", _download()), _step(results, "data", data)]
    for point in points:
        steps.append(f"{_profile(results, int(point.split('x')[0]))}; {_measure(results, point)}")
    steps += [_measure(results, probe) for probe in probes]
    head = " ".join(f"--seq {s}" for s in seqs)
    steps.append(
        _step(
            results,
            "bench-head-loss",
            f"python scripts/opt_gemma/bench_head_loss.py {head} --out {results}/bench-head-loss.json",
        )
    )
    steps.append("nvidia-smi")
    return "; ".join(steps)


def _hosttime_script(stage: Path, points: list[str], results: str, verify: bool) -> str:
    """Data, then per point one unprofiled run under ``host_timing.py``, which alternates the cached prelude in blocks
    of steps, and its summary; with ``verify`` the run checks the cache against the uncached walk instead."""
    _, revision = _row_model()
    seqs = sorted({int(p.split("x")[0]) for p in points})
    data = f"python scripts/benchmarks/reference/compare.py data {ROW} --root {REF_ROOT} " + " ".join(
        f"--seq {s}" for s in seqs
    )
    steps = [f"mkdir -p {results}", _step(results, "download", _download()), _step(results, "data", data)]
    for point in points:
        seq, batch = (int(v) for v in point.split("x"))
        _render_config(stage, f"hosttime-{point}.yaml", seq, batch, HOST_TIMING_STEPS, f"{SCRATCH}/hosttime/{point}")
        log = f"{results}/hosttime-{point}.jsonl"
        train = (
            f"torchrun --nproc_per_node={NPROC} --master_addr=127.0.0.1 --master_port=29511 "
            f"scripts/opt_gemma/host_timing.py run --out {log}{' --verify' if verify else ''} -- "
            f"/overlay/hosttime-{point}.yaml "
            f"--model_revision={revision}"
        )
        summary = f"python scripts/opt_gemma/host_timing.py summarize {log} | tee {results}/hosttime-{point}.json"
        steps.append(_step(results, f"hosttime-{point}", train))
        if not verify:
            steps.append(_step(results, f"hosttime-summary-{point}", summary))
    return "; ".join([*steps, "nvidia-smi"])


def _tests_script(commands: list[str], results: str) -> str:
    # Each command runs even when an earlier one fails; the job's status is the last command's.
    steps = [
        f"echo '===== command {i}' | tee -a {results}/tests.log; ( {c} ) 2>&1 | tee -a {results}/tests.log"
        for i, c in enumerate(commands)
    ]
    return f"mkdir -p {results}; " + "; ".join(steps)


def _stage_relaxed_repeats(stage: Path) -> None:
    _git("fetch", "-q", "halo", "competition")
    (stage / "relaxed_repeats.py").write_text(_git("show", f"FETCH_HEAD:{RELAXED_REPEATS}"))


def _compare_script(points: str, repeats: int, results: str, preview: bool) -> str:
    out = f"{SCRATCH}/compare"
    runner = ["/overlay/relaxed_repeats.py", "preview"] if preview else ["scripts/benchmarks/reference/compare.py"]
    command = [
        "python", *runner, "run", ROW, "--base", _base_commit(),
        "--root", REF_ROOT, "--repeats", str(repeats), "--out", out,
    ]  # fmt: skip
    if points != "all":
        command += ["--points", points]
    # The launches' records and logs; their training output directories stay on the job's disk.
    keep = "\\( -name '*.json' -o -name '*.log' -o -name '*.yaml' -o -name '*.txt' \\) -not -path '*/output/*'"
    return (
        f"mkdir -p {results} && {_download()} && "
        f"( {shlex.join(command)} 2>&1 | tee {results}/compare.log ); "
        f"python scripts/benchmarks/reference/compare.py report {out} 2>&1 | tee {results}/report.txt; "
        f"mkdir -p {results}/out && cd {out} && find . {keep} -exec cp --parents {{}} {results}/out/ \\;"
    )


def _bench_script(results: str) -> str:
    """The single-GPU microbenchmarks: the head loss's chunk budget and FlexAttention's tiles."""
    benches = {
        "bench-head-loss": (
            "python scripts/opt_gemma/bench_head_loss.py --seq 4096 --seq 8192 --seq 16384 "
            "--chunk-mem-const 1 --chunk-mem-const 8 --chunk-mem-const 16 --chunk-mem-const 32 "
            "--chunk-mem-const 128 --accum fp32 --accum param"
        ),
        "bench-flex-tiles": (
            "python scripts/opt_gemma/bench_flex_tiles.py --seq 4096 --seq 1024 --seq 2048 --seq 8192 --seq 16384"
        ),
    }
    steps = [f"mkdir -p {results}"]
    steps += [_step(results, name, f"{command} --out {results}/{name}.json") for name, command in benches.items()]
    return "; ".join([*steps, "nvidia-smi"])


def _job_spec(name: str, stage: Path, script: str, timeout: str, bucket: str, flavor: str, dry_run: bool) -> list[str]:
    return [
        "hf", "jobs", "run", "--dry-run" if dry_run else "--detach",
        "--name", name, "--flavor", flavor, "--timeout", timeout,
        "--secrets", "HF_TOKEN",
        "-e", f"HF_HOME={SCRATCH}/hf", "-e", f"HALO_DATA_ROOT={SCRATCH}/halo", "-e", f"TMPDIR={SCRATCH}/tmp",
        "-e", f"REF_ROOT={REF_ROOT}",
        "-e", "PYTHONPATH=/workspace", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "HALO_IN_CONTAINER=1",
        "-v", f"{stage}:/overlay:ro",
        "-v", f"hf://buckets/{bucket}:/outputs",
        IMAGE, "--", "bash", "-lc", f"set -uo pipefail; {script}",
    ]  # fmt: skip


def _job_id(output: str) -> str:
    found = re.search(r"\b([0-9a-f]{24})\b", output)
    if not found:
        raise SystemExit(f"no job id in the submission's output:\n{output}")
    return found.group(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=("phase1", "hosttime", "tests", "compare", "preview", "bench"))
    parser.add_argument("--tests", default="", help="shell commands separated by ';'")
    parser.add_argument("--points", default="4096x1,8192x1")
    parser.add_argument("--probe", default="", help="phase1: points measured only to see whether they fit")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", default="")
    parser.add_argument("--bucket", default="LordNeel/halo-runs")
    parser.add_argument("--flavor", default=FLAVOR)
    parser.add_argument("--results", default=str(CHECKOUT.parent / "opt-gemma-results"))
    parser.add_argument("--verify", action="store_true", help="hosttime: check the cached prelude, time nothing")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    commit = _git("rev-parse", "HEAD").strip()
    if dirty := _git("status", "--porcelain", "--untracked-files=no"):
        print(f"warning: uncommitted changes are not shipped; the job runs {commit[:12]}:\n{dirty}", file=sys.stderr)
    # The process id keeps jobs launched in the same second apart, in the bucket and locally.
    stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    remote = f"opt-gemma/{args.stage}/{stamp}-{commit[:12]}"
    results = f"/outputs/{remote}"
    stage = _stage(commit)
    if args.stage == "phase1":
        probes = [p for p in args.probe.split(",") if p]
        script = _phase1_script(stage, args.points.split(","), probes, results)
    elif args.stage == "hosttime":
        script = _hosttime_script(stage, args.points.split(","), results, args.verify)
    elif args.stage == "tests":
        script = _tests_script([c.strip() for c in args.tests.split(";") if c.strip()], results)
    elif args.stage == "bench":
        script = _bench_script(results)
    else:
        if args.stage == "preview":
            _stage_relaxed_repeats(stage)
        script = _compare_script(args.points, args.repeats, results, preview=args.stage == "preview")
    timeout = args.timeout or {"phase1": "50m", "hosttime": "45m", "tests": "1h", "bench": "1h"}.get(args.stage, "3h")
    name = f"opt-gemma-{args.stage}-{commit[:8]}"
    spec = _job_spec(name, stage, f"{_prologue(commit)} && {script}", timeout, args.bucket, args.flavor, args.dry_run)
    print(shlex.join(spec))
    submitted = subprocess.run(spec, capture_output=True, text=True)
    print(submitted.stdout + submitted.stderr)
    if args.dry_run or submitted.returncode:
        raise SystemExit(submitted.returncode)
    job = _job_id(submitted.stdout + submitted.stderr)
    local = Path(args.results) / f"hf-{stamp}-{args.stage}"
    local.mkdir(parents=True, exist_ok=True)
    (local / "meta.json").write_text(
        json.dumps(
            {"job": job, "commit": commit, "stage": args.stage, "image": IMAGE, "flavor": args.flavor}, indent=1
        )
    )
    print(f"[opt-gemma] job {job} for {commit[:12]}; results in {local}", flush=True)
    subprocess.run(["hf", "jobs", "wait", job], check=False)
    logs = subprocess.run(["hf", "jobs", "logs", job], capture_output=True, text=True).stdout
    (local / "job.log").write_text(logs)
    subprocess.run(["hf", "buckets", "sync", f"hf://buckets/{args.bucket}/{remote}", str(local)], check=False)
    print(logs[-6000:])
    print(f"[opt-gemma] done: {local}")


if __name__ == "__main__":
    main()
