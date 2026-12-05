"""The opt-hf work on Hugging Face Jobs, CPU only: profile the Qwen3-4B CPU reference rows, compare the base commit
with HEAD on one row with ``compare.py run``, or run test commands in the image over HEAD. A job clones HEAD from a
git bundle mounted read-only at /overlay over the image's /workspace, so it runs a commit you can name and the kit can
export the base tree with git. Scratch (HF_HOME, the kit's root) stays on the job's own disk, so no network filesystem
enters a measured clock; results go to the bucket, which this script syncs down once the job ends.

    python3 scripts/opt_hf/hf_jobs.py profile
    python3 scripts/opt_hf/hf_jobs.py compare --row qwen3-4b-tokenization-cpu16 --repeats 3
    python3 scripts/opt_hf/hf_jobs.py tests --tests "ruff check .;pytest -m cpu tests/cpu/data"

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

ROWS = ("qwen3-4b-data-processing-cpu16", "qwen3-4b-tokenization-cpu16")
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# 32 dedicated vCPUs: on cpu-xl the CPU seconds of identical launches varied by half, too noisy to resolve a gain.
FLAVOR = "cpu-performance"
CHECKOUT = Path(__file__).resolve().parents[2]
BASE_COMMIT_FILE = "competition/submission.yaml"
ROWS_FILE = "scripts/benchmarks/reference/rows.yaml"
KIT = "scripts/benchmarks/reference"
# The job's own disk: its container storage, deleted when the job ends.
SCRATCH = "/scratch"


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(CHECKOUT), *args], check=True, capture_output=True, text=True).stdout


def _base_commit() -> str:
    text = (CHECKOUT / BASE_COMMIT_FILE).read_text()
    return re.search(r'^base_commit: "([0-9a-f]{40})"$', text, re.MULTILINE).group(1)


def _row_model(row: str) -> tuple[str, str]:
    """The row's model id and revision, read from rows.yaml as text: this host has no PyYAML."""
    block = _git("show", f"HEAD:{ROWS_FILE}").split(f"- id: {row}\n", 1)[1].split("\n  - id:", 1)[0]
    found = re.search(r"model: \{id: ([^,]+), revision: ([0-9a-f]+)\}", block)
    return found.group(1), found.group(2)


def _stage(commit: str) -> Path:
    """A directory holding HEAD's history as one bundle, which the job mounts at /overlay."""
    stage = Path(tempfile.mkdtemp(prefix="opt-hf-"))
    _git("bundle", "create", "-q", str(stage / "checkout.bundle"), "HEAD")
    (stage / "commit").write_text(commit + "\n")
    return stage


def _prologue(commit: str) -> str:
    """Replace the image's /workspace with ``commit``, check that Python imports Halo from it, and record the host."""
    return (
        f"mkdir -p {SCRATCH} && cd / && rm -rf /workspace && "
        "git clone -q --no-checkout /overlay/checkout.bundle /workspace && "
        f"git -C /workspace checkout -q --detach {commit} && cd /workspace && "
        "python -c 'import halo; assert halo.__file__.startswith(\"/workspace/\"), halo.__file__' && "
        "nproc && ( lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|Core|Socket' || true ) && df -h / | tail -1"
    )


def _tests_script(commands: list[str], results: str) -> str:
    # Each command runs even when an earlier one fails; the job's status is the last command's.
    steps = [
        f"echo '===== command {i}' | tee -a {results}/tests.log; ( {c} ) 2>&1 | tee -a {results}/tests.log"
        for i, c in enumerate(commands)
    ]
    return f"mkdir -p {results}; " + "; ".join(steps)


def _profile_script(measures: int, profile_args: str, timeline: bool, results: str) -> str:
    """Per row, ``measures`` cold ``compare.py measure`` launches (the first one warms the host), then one in-process
    profile of the bake's stages (profile_bake.py) on the rows' shared tokenizer, and with ``timeline`` the 16-worker
    tokenize map's timeline."""
    steps = [f"mkdir -p {results}", f"lscpu -e > {results}/lscpu.txt"]
    for row in ROWS:
        for repeat in range(1, measures + 1):
            out = f"{SCRATCH}/measure/{row}/{repeat}"
            steps.append(
                f"( python {KIT}/compare.py measure {row} --root {SCRATCH}/reference --out {out} "
                f"> {results}/measure-{row}-{repeat}.log 2>&1; mkdir -p {results}/{row}/{repeat}; "
                f"( cd {out} && find . \\( -name '*.json' -o -name '*.log' \\) -exec cp --parents {{}} {results}/{row}/{repeat}/ \\; ); "
                f"tail -1 {results}/measure-{row}-{repeat}.log )"
            )
    model, revision = _row_model(ROWS[0])
    download = (
        "MODEL_DIR=$(python -c 'import sys; from huggingface_hub import snapshot_download; "
        f'sys.path.insert(0, "."); from {KIT.replace("/", ".")}.canonical import TOKENIZER_FILES; '
        "print(snapshot_download(sys.argv[1], revision=sys.argv[2], allow_patterns=TOKENIZER_FILES))' "
        + shlex.join([model, revision])
        + ")"
    )
    steps += [
        f"python {KIT}/preparation.py fetch {SCRATCH}/sample.parquet > /dev/null",
        download,
        f"( TOKENIZERS_PARALLELISM=false taskset -c 0 python scripts/opt_hf/profile_bake.py --sample "
        f'{SCRATCH}/sample.parquet --model-dir "$MODEL_DIR" --out {results}/profile {profile_args} '
        f"> {results}/profile.log 2>&1; "
        f"tail -40 {results}/profile.log )",
    ]
    if timeline:
        steps.append(
            f"( TOKENIZERS_PARALLELISM=false python scripts/opt_hf/profile_bake.py --timeline --sample "
            f'{SCRATCH}/sample.parquet --model-dir "$MODEL_DIR" --out {results}/timeline '
            f"> {results}/timeline.log 2>&1; tail -30 {results}/timeline.log )"
        )
    return " && ".join(steps)


def _compare_script(row: str, repeats: int, base: str, results: str) -> str:
    out = f"{SCRATCH}/compare"
    command = [
        "python", f"{KIT}/compare.py", "run", row, "--base", base,
        "--root", f"{SCRATCH}/reference", "--repeats", str(repeats), "--out", out,
    ]  # fmt: skip
    keep = "\\( -name '*.json' -o -name '*.log' -o -name '*.yaml' -o -name '*.txt' \\) -not -path '*/output/*'"
    return (
        f"mkdir -p {results} && ( {shlex.join(command)} 2>&1 | tee {results}/compare.log ); "
        f"python {KIT}/compare.py report {out} 2>&1 | tee {results}/report.txt; "
        f"mkdir -p {results}/out && cd {out} && find . {keep} -exec cp --parents {{}} {results}/out/ \\;"
    )


def _job_spec(name: str, stage: Path, script: str, timeout: str, bucket: str, flavor: str, dry_run: bool) -> list[str]:
    return [
        "hf", "jobs", "run", "--dry-run" if dry_run else "--detach",
        "--name", name, "--flavor", flavor, "--timeout", timeout,
        "--secrets", "HF_TOKEN",
        "-e", f"HF_HOME={SCRATCH}/hf", "-e", f"HALO_DATA_ROOT={SCRATCH}/halo", "-e", f"TMPDIR={SCRATCH}/tmp",
        "-e", "PYTHONPATH=/workspace", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "HALO_IN_CONTAINER=1",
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
    parser.add_argument("stage", choices=("profile", "compare", "tests"))
    parser.add_argument("--row", choices=ROWS, default=ROWS[1])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--base", default="", help="compare: the base commit, by default submission.yaml's")
    parser.add_argument("--measures", type=int, default=2, help="profile: cold measure launches per row")
    parser.add_argument("--profile-args", default="", help="profile: flags for profile_bake.py, e.g. --encode-only")
    parser.add_argument("--timeline", action="store_true", help="profile: also the 16-worker map's timeline")
    parser.add_argument("--tests", default="", help="shell commands separated by ';'")
    parser.add_argument("--timeout", default="")
    parser.add_argument("--bucket", default="LordNeel/halo-runs")
    parser.add_argument("--flavor", default=FLAVOR)
    parser.add_argument("--results", default=str(CHECKOUT.parent / "opt-hf-results"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    commit = _git("rev-parse", "HEAD").strip()
    if dirty := _git("status", "--porcelain", "--untracked-files=no"):
        print(f"warning: uncommitted changes are not shipped; the job runs {commit[:12]}:\n{dirty}", file=sys.stderr)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    remote = f"opt-hf/{args.stage}/{stamp}-{commit[:12]}"
    results = f"/outputs/{remote}"
    stage = _stage(commit)
    if args.stage == "tests":
        script = _tests_script([c.strip() for c in args.tests.split(";") if c.strip()], results)
    elif args.stage == "profile":
        script = _profile_script(args.measures, args.profile_args, args.timeline, results)
    else:
        script = _compare_script(args.row, args.repeats, args.base or _base_commit(), results)
    timeout = args.timeout or ("1h" if args.stage != "compare" else "2h")
    name = f"opt-hf-{args.stage}-{commit[:8]}"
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
    print(f"[opt-hf] job {job} for {commit[:12]}; results in {local}", flush=True)
    subprocess.run(["hf", "jobs", "wait", job], check=False)
    logs = subprocess.run(["hf", "jobs", "logs", job], capture_output=True, text=True).stdout
    (local / "job.log").write_text(logs)
    subprocess.run(["hf", "buckets", "sync", f"hf://buckets/{args.bucket}/{remote}", str(local)], check=False)
    print(logs[-6000:])
    print(f"[opt-hf] done: {local}")


if __name__ == "__main__":
    main()
