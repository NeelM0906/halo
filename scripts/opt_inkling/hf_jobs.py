"""The opt-inkling work on Hugging Face Jobs, one H200: run test commands in the image over HEAD, or compare the base
commit with HEAD with ``compare.py run``. A job clones HEAD from a git bundle mounted read-only at /overlay over the
image's /workspace, so it runs a commit you can name and the kit can export the base tree with git; it downloads
the row's model at its pinned revision onto the job's disk, and copies results to the bucket, which this script
syncs down once the job ends.

    python3 scripts/opt_inkling/hf_jobs.py tests --tests "pytest -m cpu tests/cpu/kernels;python x.py"
    python3 scripts/opt_inkling/hf_jobs.py compare --points 1024x1,4096x1,8192x1 --repeats 3
    python3 scripts/opt_inkling/hf_jobs.py compare --preview --points 1024x1,4096x1,16384x1
    python3 scripts/opt_inkling/hf_jobs.py profile --points 4096x1,8192x1

Uses the local ``hf`` CLI's login for the job and the bucket; ``--dry-run`` prints the job spec and submits nothing."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROW = "inkling2-mini-sft-lora-1gpu"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
FLAVOR = "h200"
CHECKOUT = Path(__file__).resolve().parents[2]
BASE_COMMIT_FILE = "competition/submission.yaml"
ROWS_FILE = "scripts/benchmarks/reference/rows.yaml"
# The job's own disk: its container storage, deleted when the job ends.
SCRATCH = "/scratch"
# The competition branch's preview runner, staged outside the checkout so the kit's head state stays HEAD's: the
# branch on the upstream remote and the runner's path in it.
COMPETITION_REMOTE, COMPETITION_BRANCH = "halo", "competition"
RELAXED_REPEATS = ("competition", "relaxed_repeats.py")


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(CHECKOUT), *args], check=True, capture_output=True, text=True).stdout


def _base_commit() -> str:
    text = (CHECKOUT / BASE_COMMIT_FILE).read_text()
    return re.search(r'^base_commit: "([0-9a-f]{40})"$', text, re.MULTILINE).group(1)


def _row_model() -> tuple[str, str]:
    """The row's model id and revision, read from rows.yaml as text: this host has no PyYAML."""
    block = _git("show", f"HEAD:{ROWS_FILE}").split(f"- id: {ROW}\n", 1)[1].split("\n  - id:", 1)[0]
    found = re.search(r"model: \{id: ([^,]+), revision: ([0-9a-f]+)\}", block)
    return found.group(1), found.group(2)


def _stage(commit: str, preview: bool) -> Path:
    """A directory holding HEAD's history as one bundle, and for a preview the competition branch's runner, which the
    job mounts at /overlay."""
    stage = Path(tempfile.mkdtemp(prefix="opt-inkling-hf-"))
    _git("bundle", "create", "-q", str(stage / "checkout.bundle"), "HEAD")
    (stage / "commit").write_text(commit + "\n")
    if preview:
        _git("fetch", "-q", COMPETITION_REMOTE, COMPETITION_BRANCH)
        runner = f"{COMPETITION_REMOTE}/{COMPETITION_BRANCH}:{'/'.join(RELAXED_REPEATS)}"
        (stage / RELAXED_REPEATS[-1]).write_text(_git("show", runner))
    return stage


def _prologue(commit: str) -> str:
    """Replace the image's /workspace with ``commit`` and check that Python imports Halo from it."""
    return (
        f"mkdir -p {SCRATCH} && cd / && rm -rf /workspace && "
        "git clone -q --no-checkout /overlay/checkout.bundle /workspace && "
        f"git -C /workspace checkout -q --detach {commit} && cd /workspace && "
        "python -c 'import halo; assert halo.__file__.startswith(\"/workspace/\"), halo.__file__' && "
        "( nvidia-smi --query-gpu=name,memory.total --format=csv || true ) && df -h / | tail -1"
    )


def _tests_script(commands: list[str], results: str) -> str:
    # Each command runs even when an earlier one fails; the job's status is the last command's.
    steps = [
        f"echo '===== command {i}' | tee -a {results}/tests.log; ( {c} ) 2>&1 | tee -a {results}/tests.log"
        for i, c in enumerate(commands)
    ]
    return f"mkdir -p {results}; " + "; ".join(steps)


def _compare_script(points: str, repeats: int, results: str, preview: bool) -> str:
    model, revision = _row_model()
    out = f"{SCRATCH}/compare"
    runner = ["/overlay/relaxed_repeats.py", "preview"] if preview else ["scripts/benchmarks/reference/compare.py"]
    command = [
        "python", *runner, "run", ROW, "--base", _base_commit(),
        "--root", f"{SCRATCH}/reference", "--repeats", str(repeats), "--out", out,
    ]  # fmt: skip
    if points != "all":
        command += ["--points", points]
    download = (
        "python -c 'import sys; from huggingface_hub import snapshot_download; "
        "print(snapshot_download(sys.argv[1], revision=sys.argv[2]))' " + shlex.join([model, revision])
    )
    # The launches' records and logs; their training output directories stay on the job's disk.
    keep = "\\( -name '*.json' -o -name '*.log' -o -name '*.yaml' -o -name '*.txt' \\) -not -path '*/output/*'"
    return (
        f"mkdir -p {results} && {download} && "
        f"( {shlex.join(command)} 2>&1 | tee {results}/compare.log ); "
        f"python scripts/benchmarks/reference/compare.py report {out} 2>&1 | tee {results}/report.txt; "
        f"mkdir -p {results}/out && cd {out} && find . {keep} -exec cp --parents {{}} {results}/out/ \\;"
    )


def _render_profile_configs(stage: Path, points: list[str], steps: int) -> None:
    """Each point's run of the row's config, rendered as compare.py would at the job's paths, into the stage."""
    config = re.search(
        r"\n    config: (\S+)\n", _git("show", f"HEAD:{ROWS_FILE}").split(f"- id: {ROW}\n", 1)[1]
    ).group(1)
    template = _git("show", f"HEAD:{config}")
    for point in points:
        seq, batch = point.split("x")
        values = {
            "REF_SEQ": seq,
            "REF_BATCH": batch,
            "REF_STEPS": str(steps),
            "REF_DATA": f"{SCRATCH}/reference/data/{ROW}/s{seq}/halo",
            "REF_OUTPUT_DIR": f"{SCRATCH}/profile/{point}/output",
        }
        rendered = re.sub(r"\$\{(REF_[A-Z0-9_]+)\}", lambda m, values=values: values[m.group(1)], template)
        if "${REF_" in rendered:
            raise SystemExit(f"unfilled placeholder in {config}")
        (stage / f"profile-{point}.yaml").write_text(rendered)


def _profile_script(points: list[str], results: str) -> str:
    """Per point, a short run with TorchProfilerCallback over steps 3 to 5 and profile_summary.py over the window."""
    model, revision = _row_model()
    seqs = " ".join(f"--seq {point.split('x')[0]}" for point in points)
    steps = [
        f"mkdir -p {results}",
        "python -c 'import sys; from huggingface_hub import snapshot_download; "
        "print(snapshot_download(sys.argv[1], revision=sys.argv[2]))' " + shlex.join([model, revision]),
        f"python scripts/benchmarks/reference/compare.py data {ROW} --root {SCRATCH}/reference {seqs}",
    ]
    for point in points:
        trace = f"{SCRATCH}/profile/{point}/trace"
        steps += [
            f"( PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py "
            f"/overlay/profile-{point}.yaml --enable_torch_profiler=true --profiler_wait=1 --profiler_warmup=1 "
            f"--profiler_active=3 --profiler_output_dir={trace} > {results}/train-{point}.log 2>&1 )",
            f"python scripts/opt_inkling/profile_summary.py --trace $(ls {trace}/*.trace.json.gz | tail -1) "
            f"--steps 3 --out {results}/summary-{point}",
            f"cp $(ls {trace}/*.trace.json.gz | tail -1) {results}/summary-{point}/trace.json.gz",
        ]
    return " && ".join(steps)


def _job_spec(
    name: str, stage: Path, script: str, timeout: str, bucket: str, flavor: str, env: list[str], dry_run: bool
) -> list[str]:
    return [
        "hf", "jobs", "run", "--dry-run" if dry_run else "--detach",
        "--name", name, "--flavor", flavor, "--timeout", timeout,
        "--secrets", "HF_TOKEN",
        "-e", f"HF_HOME={SCRATCH}/hf", "-e", f"HALO_DATA_ROOT={SCRATCH}/halo", "-e", f"TMPDIR={SCRATCH}/tmp",
        "-e", "PYTHONPATH=/workspace", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "HALO_IN_CONTAINER=1",
        *(flag for pair in env for flag in ("-e", pair)),
        "-v", f"{stage}:/overlay:ro",
        "-v", f"hf://buckets/{bucket}:/outputs",
        IMAGE, "--", "bash", "-lc", f"set -uo pipefail; mkdir -p {SCRATCH}/tmp; {script}",
    ]  # fmt: skip


def _job_id(output: str) -> str:
    found = re.search(r"\b([0-9a-f]{24})\b", output)
    if not found:
        raise SystemExit(f"no job id in the submission's output:\n{output}")
    return found.group(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=("tests", "compare", "profile"))
    parser.add_argument("--tests", default="", help="shell commands separated by ';'")
    parser.add_argument("--points", default="4096x1,8192x1")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--preview", action="store_true", help="compare through relaxed_repeats.py preview")
    parser.add_argument("--timeout", default="")
    parser.add_argument(
        "--env", action="append", default=[], help="KEY=VALUE set in the job, so on both sides of a compare"
    )
    parser.add_argument("--bucket", default="LordNeel/halo-runs")
    parser.add_argument("--flavor", default=FLAVOR, help="h200 for measurements; h200x4 for multi-GPU tests")
    parser.add_argument("--results", default=str(CHECKOUT.parent / "opt-inkling-results"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    commit = _git("rev-parse", "HEAD").strip()
    if dirty := _git("status", "--porcelain", "--untracked-files=no"):
        print(f"warning: uncommitted changes are not shipped; the job runs {commit[:12]}:\n{dirty}", file=sys.stderr)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    remote = f"opt-inkling/{args.stage}/{stamp}-{commit[:12]}"
    results = f"/outputs/{remote}"
    if args.preview and args.repeats not in (1, 2):
        args.repeats = 1
    stage = _stage(commit, args.preview)
    if args.stage == "tests":
        script = _tests_script([c.strip() for c in args.tests.split(";") if c.strip()], results)
    elif args.stage == "profile":
        _render_profile_configs(stage, args.points.split(","), steps=6)
        script = _profile_script(args.points.split(","), results)
    else:
        script = _compare_script(args.points, args.repeats, results, args.preview)
    timeout = args.timeout or ("1h" if args.stage == "tests" else "8h")
    name = f"opt-inkling-{'preview' if args.preview else args.stage}-{commit[:8]}"
    spec = _job_spec(
        name, stage, f"{_prologue(commit)} && {script}", timeout, args.bucket, args.flavor, args.env, args.dry_run
    )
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
    print(f"[opt-inkling] job {job} for {commit[:12]}; results in {local}", flush=True)
    subprocess.run(["hf", "jobs", "wait", job], check=False)
    logs = subprocess.run(["hf", "jobs", "logs", job], capture_output=True, text=True).stdout
    (local / "job.log").write_text(logs)
    subprocess.run(["hf", "buckets", "sync", f"hf://buckets/{args.bucket}/{remote}", str(local)], check=False)
    print(logs[-6000:])
    print(f"[opt-inkling] done: {local}")


if __name__ == "__main__":
    main()
