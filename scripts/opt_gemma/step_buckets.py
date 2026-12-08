"""Split each profiled step of a TorchProfilerCallback trace into buckets: GPU time per bucket (optimizer and grad
norm, FSDP collectives and copies, DeepEP and the MoE permute, model compute), the collective time no compute kernel
covers, and the GPU's idle time charged to the host code that launched the work ending each gap, with the host syncs
that returned inside a gap. Profiling Python stacks slows the host, so idle time here is an upper bound."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from scripts.opt_gemma.profile_summary import (
    GPU_CATEGORIES,
    LAUNCH_CATEGORIES,
    STACK_CATEGORIES,
    SYNC_CALLS,
    _enclosing,
    _load_trace,
)

# Matched frame by frame from the kernel's own name outward; the first frame that matches names the bucket.
BUCKETS = (
    ("fsdp: deferred grad sweep", re.compile(r"grad_sync\.py")),
    ("optimizer: grad norm and clip", re.compile(r"grad_clipping\.py|clip_grad|local_grad_norm")),
    ("optimizer: AdamWBF16", re.compile(r"adamw_bf16\.py|_adam_bf16_sr_kernel|Optimizer\.step")),
    ("fsdp: collectives", re.compile(r"ncclDevKernel_(AllGather|ReduceScatter)")),
    ("fsdp: all-reduce", re.compile(r"ncclDevKernel_AllReduce")),
    ("fsdp: copies and hooks", re.compile(r"torch/distributed/fsdp|halo/distributed/fsdp\.py|FSDP::")),
    ("deepep: dispatch and combine", re.compile(r"deep_ep|deepep/")),
    ("moe: permute, sort, route", re.compile(r"moe_permute|moe_route_sort|_CountingSort|moe_layer/")),
    (
        "loss and head",
        re.compile(r"_fused_causal_lm_loss|fused_linear_cross_entropy|liger_cross_entropy\b|LigerCrossEntropy"),
    ),
    ("metrics and step guard", re.compile(r"trainers/metrics|step_guard|consensus\.py")),
)
COMM_KERNELS = re.compile(r"ncclDevKernel|deep_ep")
HOST_FRAMES = re.compile(
    r"(halo/[\w/]+\.py\(\d+\): \w+|transformers/[\w/]+\.py\(\d+\): \w+|torch/[\w/]+\.py\(\d+\): \w+)"
)


def _bucket(names: str, backward: bool) -> str:
    """The bucket of the innermost frame any pattern matches, so an outer wrapper (the fused head's forward around
    the whole model) never claims what its callees launched."""
    for frame in names.split(" | "):
        for label, pattern in BUCKETS:
            if pattern.search(frame):
                return label
    return "model backward" if backward else "model forward"


def _union(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _length(intervals: list[tuple[float, float]]) -> float:
    return sum(end - start for start, end in intervals)


def _minus(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    """Length of the union ``a`` not covered by the union ``b``."""
    left, j = 0.0, 0
    for start, end in a:
        cursor = start
        while j < len(b) and b[j][1] <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k][0] < end:
            if b[k][0] > cursor:
                left += b[k][0] - cursor
            cursor = max(cursor, b[k][1])
            k += 1
        left += max(0.0, end - cursor)
    return left


def summarize(path: Path) -> dict:
    events = _load_trace(path)
    steps = sorted(
        (e for e in events if e.get("cat") == "user_annotation" and e["name"].startswith("ProfilerStep")),
        key=lambda e: e["ts"],
    )
    main_tid = steps[0]["tid"]
    gpu = [e for e in events if e.get("cat") in GPU_CATEGORIES and e.get("ph") == "X"]
    launches = {
        e["args"]["correlation"]: e
        for e in events
        if e.get("cat") in LAUNCH_CATEGORIES and e.get("ph") == "X" and "correlation" in e.get("args", {})
    }
    stack_events: dict[int, list[dict]] = defaultdict(list)
    for e in events:
        if e.get("cat") in STACK_CATEGORIES and e.get("ph") == "X":
            stack_events[e["tid"]].append(e)
    queries: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for index, kernel in enumerate(gpu):
        launch = launches.get(kernel.get("args", {}).get("correlation"))
        if launch is not None:
            queries[launch["tid"]].append((launch["ts"], index))
    names_of: dict[int, str] = {}
    for tid, thread_queries in queries.items():
        for key, stack in _enclosing(stack_events.get(tid, []), thread_queries).items():
            names_of[key] = " | ".join(e["name"] for e in reversed(stack))

    syncs = sorted(
        (e["ts"] + e["dur"], e["dur"])
        for e in events
        if e.get("cat") in LAUNCH_CATEGORIES and e.get("tid") == main_tid and SYNC_CALLS.search(e["name"])
    )

    def frame_of(index: int) -> str:
        names = names_of.get(index, "")
        found = HOST_FRAMES.findall(names)
        return " < ".join(found[:2]) if found else names.split(" | ")[0][:80] or "(no host frame)"

    per_step = []
    for step in steps:
        start, end = step["ts"], step["ts"] + step["dur"]
        kernels = []
        for index, e in enumerate(gpu):
            launch = launches.get(e.get("args", {}).get("correlation"))
            if launch is None or not (start <= launch["ts"] < end):
                continue
            kernels.append((index, e))
        busy: Counter = Counter()
        count: Counter = Counter()
        comm, compute = [], []
        for index, e in kernels:
            launch = launches[e["args"]["correlation"]]
            label = _bucket(e["name"] + " | " + names_of.get(index, ""), backward=launch["tid"] != main_tid)
            busy[label] += e["dur"]
            count[label] += 1
            (comm if COMM_KERNELS.search(e["name"]) else compute).append((e["ts"], e["ts"] + e["dur"]))
        comm_u, compute_u = _union(comm), _union(compute)
        everything = _union(comm + compute)
        gpu_start = min((s for s, _ in everything), default=start)
        gpu_end = max((t for _, t in everything), default=end)
        # Idle gaps inside the step's GPU span, each charged to the frames that launched the kernel ending it.
        gaps, reach = [], None
        for index, e in sorted(kernels, key=lambda item: item[1]["ts"]):
            if reach is not None and e["ts"] - reach > 20:
                gaps.append((reach, e["ts"], index))
            reach = max(reach or e["ts"], e["ts"] + e["dur"])
        idle: Counter = Counter()
        synced: Counter = Counter()
        for a, b, index in gaps:
            frame = frame_of(index)
            idle[frame] += b - a
            if any(a <= done <= b for done, _ in syncs):
                synced[frame] += b - a
        per_step.append(
            {
                "step": step["name"],
                "cpu_wall_ms": round(step["dur"] / 1e3, 2),
                "gpu_span_ms": round((gpu_end - gpu_start) / 1e3, 2),
                "gpu_busy_ms": round(_length(everything) / 1e3, 2),
                "compute_busy_ms": round(_length(compute_u) / 1e3, 2),
                "comm_busy_ms": round(_length(comm_u) / 1e3, 2),
                "comm_exposed_ms": round(_minus(comm_u, compute_u) / 1e3, 2),
                "gpu_idle_ms": round(sum(b - a for a, b, _ in gaps) / 1e3, 2),
                "idle_after_a_sync_ms": round(sum(synced.values()) / 1e3, 2),
                "kernel_ms_by_bucket": {k: round(v / 1e3, 2) for k, v in busy.most_common()},
                "kernels_by_bucket": dict(count.most_common()),
                "idle_ms_by_launching_frame": {k: round(v / 1e3, 2) for k, v in idle.most_common(25)},
                "idle_after_a_sync_ms_by_frame": {k: round(v / 1e3, 2) for k, v in synced.most_common(10)},
            }
        )
    return {"trace": str(path), "steps": per_step}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.trace)
    args.out.write_text(json.dumps(summary, indent=1) + "\n")
    for step in summary["steps"]:
        print(json.dumps({k: v for k, v in step.items() if not isinstance(v, dict)}))
        for key in (
            "kernel_ms_by_bucket",
            "kernels_by_bucket",
            "idle_ms_by_launching_frame",
            "idle_after_a_sync_ms_by_frame",
        ):
            print(f"  {key}: {json.dumps(step[key])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
