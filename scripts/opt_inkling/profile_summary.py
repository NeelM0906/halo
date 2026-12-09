"""Summarize one TorchProfilerCallback window: GPU time by kernel, by phase (forward, recompute, backward, optimizer)
and by the module that launched it, host-side synchronizations and gaps, and the live allocations at the peak of a
CUDA memory snapshot. Writes ``summary.json`` and ``summary.txt``; reads the trace and the snapshot only."""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

from scripts.docs.references import PACKAGE

GPU_CATEGORIES = ("kernel", "gpu_memcpy", "gpu_memset")
LAUNCH_CATEGORIES = ("cuda_runtime", "cuda_driver")
STACK_CATEGORIES = ("cpu_op", "python_function", "user_annotation")
# Runtime calls that block the host on the device.
SYNC_CALLS = re.compile(
    r"cudaStreamSynchronize|cudaDeviceSynchronize|cudaEventSynchronize|cudaMemcpy(?!Async)|cuStreamSynchronize"
)
D2H_COPY = re.compile(r"cudaMemcpyAsync")
MODULE_PREFIX = "nn.Module: "
EVALUATE_PREFIX = "autograd::engine::evaluate_function: "
# Source files whose frames name an allocation's owner, innermost first.
OWNER_FILES = re.compile(
    rf"({PACKAGE}/[\w/]+\.py|transformers/models/[\w/]+\.py|transformers/integrations/[\w/]+\.py|peft/[\w/]+\.py|"
    r"liger_kernel/[\w/]+\.py|torch/utils/checkpoint\.py|torch/nn/attention/flex_attention\.py|"
    r"torch/optim/[\w/]+\.py|torch/_higher_order_ops/[\w/]+\.py|transformers/trainer\.py)"
)
GIB = 1024**3
# Shorter device gaps are the launch latency between back-to-back kernels.
IDLE_GAP_US = 20.0


def _load_trace(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        return json.load(handle)["traceEvents"]


def _short_kernel(name: str) -> str:
    name = re.sub(r"<.*", "", name) if len(name) > 160 else name
    return name[:160]


def _module_label(name: str) -> str:
    return re.sub(r"_\d+$", "", name[len(MODULE_PREFIX) :])


def _enclosing(events: list[dict], queries: list[tuple[float, int]]) -> dict[int, list[dict]]:
    """Per query ``(ts, key)`` on one thread, the events enclosing ``ts``, outermost first."""
    intervals = sorted(events, key=lambda e: (e["ts"], -e.get("dur", 0)))
    stacks: dict[int, list[dict]] = {}
    stack: list[dict] = []
    i = 0
    for ts, key in sorted(queries):
        while i < len(intervals) and intervals[i]["ts"] <= ts:
            event = intervals[i]
            while stack and stack[-1]["ts"] + stack[-1].get("dur", 0) <= event["ts"]:
                stack.pop()
            stack.append(event)
            i += 1
        while stack and stack[-1]["ts"] + stack[-1].get("dur", 0) <= ts:
            stack.pop()
        stacks[key] = [e for e in stack if e["ts"] + e.get("dur", 0) > ts]
    return stacks


def _phase(stack: list[dict]) -> str:
    names = [e["name"] for e in stack]
    if any(n.startswith("Optimizer.step") or "optimizer.py" in n and "step" in n for n in names):
        return "optimizer"
    checkpoint = max(
        (i for i, n in enumerate(names) if "torch/utils/checkpoint.py" in n and "backward" in n), default=None
    )
    evaluates = [i for i, n in enumerate(names) if n.startswith(EVALUATE_PREFIX)]
    if checkpoint is not None:
        return "backward" if any(i > checkpoint for i in evaluates) else "recompute"
    return "backward" if evaluates else "forward"


def _innermost_module(stack: list[dict]) -> str | None:
    for event in reversed(stack):
        if event["name"].startswith(MODULE_PREFIX):
            return _module_label(event["name"])
    return None


def _innermost_halo_frame(stack: list[dict]) -> str | None:
    for event in reversed(stack):
        if event.get("cat") == "python_function" and (
            f"{PACKAGE}/" in event["name"] or "modeling_inkling2" in event["name"]
        ):
            return re.sub(r"^.*?((?:halo|transformers)/)", r"\1", event["name"])
    return None


def summarize_trace(path: Path, steps: int) -> dict:
    events = _load_trace(path)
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

    # Forward ops by (thread, sequence number), so a backward node finds the module its forward ran in.
    queries: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for index, kernel in enumerate(gpu):
        launch = launches.get(kernel.get("args", {}).get("correlation"))
        if launch is not None:
            queries[launch["tid"]].append((launch["ts"], index))
    forward_ops = [
        e
        for e in events
        if e.get("cat") == "cpu_op"
        and "Sequence number" in e.get("args", {})
        and not e["name"].startswith(EVALUATE_PREFIX)
    ]
    for index, op in enumerate(forward_ops):
        queries[op["tid"]].append((op["ts"] + 1e-3, -1 - index))

    module_of_sequence: dict[tuple, list[tuple[float, str]]] = defaultdict(list)
    kernel_stacks: dict[int, list[dict]] = {}
    for tid, thread_queries in queries.items():
        for key, stack in _enclosing(stack_events.get(tid, []), thread_queries).items():
            if key >= 0:
                kernel_stacks[key] = stack
            else:
                op = forward_ops[-1 - key]
                module = _innermost_module(stack)
                if module is not None:
                    module_of_sequence[(op["tid"], op["args"]["Sequence number"])].append((op["ts"], module))
    for entries in module_of_sequence.values():
        entries.sort()

    def backward_module(stack: list[dict]) -> str | None:
        for event in reversed(stack):
            if event["name"].startswith(EVALUATE_PREFIX):
                args = event.get("args", {})
                key = (args.get("Fwd thread id", event["tid"]), args.get("Sequence number"))
                entries = module_of_sequence.get(key)
                if entries:
                    at = bisect.bisect_left(entries, (event["ts"], "")) - 1
                    return entries[max(at, 0)][1]
                return "?" + event["name"][len(EVALUATE_PREFIX) :]
        return None

    by_kernel: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    by_phase: Counter = Counter()
    by_module: Counter = Counter()
    by_module_launches: Counter = Counter()
    by_phase_module: Counter = Counter()
    by_halo_frame: Counter = Counter()
    by_module_kernel: Counter = Counter()
    for index, kernel in enumerate(gpu):
        duration = kernel.get("dur", 0) / 1e3
        entry = by_kernel[_short_kernel(kernel["name"])]
        entry[0] += duration
        entry[1] += 1
        stack = kernel_stacks.get(index, [])
        phase = _phase(stack) if stack else "unattributed"
        module = _innermost_module(stack) if phase != "backward" else backward_module(stack)
        module = module or "(none)"
        by_phase[phase] += duration
        by_module[module] += duration
        by_module_launches[module] += 1
        by_phase_module[f"{phase} | {module}"] += duration
        by_module_kernel[f"{module} | {_short_kernel(kernel['name'])[:70]}"] += duration
        if frame := _innermost_halo_frame(stack):
            by_halo_frame[frame] += duration

    # Device busy time (union of kernel intervals) against the window's wall time.
    spans = sorted((k["ts"], k["ts"] + k.get("dur", 0)) for k in gpu)
    busy, end = 0.0, float("-inf")
    for start, stop in spans:
        if stop > end:
            busy += stop - max(start, end)
            end = stop
    window = (spans[-1][1] - spans[0][0]) if spans else 0.0

    # Each idle stretch of the device, charged to the launch that ended it: what the host was doing while it waited.
    idle_by_launch: Counter = Counter()
    idle_counts: Counter = Counter()
    largest_gaps: list[tuple[float, str]] = []
    order = sorted(range(len(gpu)), key=lambda i: gpu[i]["ts"])
    end = float("-inf")
    for index in order:
        kernel = gpu[index]
        gap = kernel["ts"] - end
        if end > float("-inf") and gap > IDLE_GAP_US:
            stack = kernel_stacks.get(index, [])
            ops = [s["name"] for s in stack if s.get("cat") == "cpu_op"]
            phase = _phase(stack) if stack else "?"
            label = f"{phase} | {_innermost_halo_frame(stack) or '-'} | {ops[-1] if ops else '?'}"
            idle_by_launch[label] += gap / 1e3
            idle_counts[label] += 1
            largest_gaps.append((gap / 1e3, label))
        end = max(end, kernel["ts"] + kernel.get("dur", 0))
    largest_gaps.sort(reverse=True)

    syncs: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for e in launches.values():
        if SYNC_CALLS.search(e["name"]):
            syncs[e["name"]][0] += e.get("dur", 0) / 1e3
            syncs[e["name"]][1] += 1
    for e in events:
        if (
            e.get("cat") == "cuda_runtime"
            and e.get("ph") == "X"
            and SYNC_CALLS.search(e["name"])
            and "correlation" not in e.get("args", {})
        ):
            syncs[e["name"]][0] += e.get("dur", 0) / 1e3
            syncs[e["name"]][1] += 1
    sync_sites: Counter = Counter()
    sync_events = [e for e in events if e.get("cat") == "cuda_runtime" and SYNC_CALLS.search(e["name"])]
    sync_queries: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for index, e in enumerate(sync_events):
        sync_queries[e["tid"]].append((e["ts"], index))
    for tid, thread_queries in sync_queries.items():
        for stack in _enclosing(stack_events.get(tid, []), thread_queries).values():
            ops = [s["name"] for s in stack if s.get("cat") == "cpu_op"]
            frame = _innermost_halo_frame(stack) or (ops[-1] if ops else "?")
            sync_sites[f"{frame} <- {ops[-1] if ops else '?'}"] += 1

    cpu_ops: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for e in events:
        if e.get("cat") == "cpu_op" and e.get("ph") == "X":
            cpu_ops[e["name"]][0] += e.get("dur", 0) / 1e3
            cpu_ops[e["name"]][1] += 1

    def top(counter, n=25):
        return [[name, round(value, 3)] for name, value in counter.most_common(n)]

    gpu_total = sum(by_phase.values())
    return {
        "trace": str(path),
        "profiled_steps": steps,
        "window_ms": round(window / 1e3, 3),
        "gpu_busy_ms": round(busy / 1e3, 3),
        "gpu_idle_fraction": round(1 - busy / window, 4) if window else None,
        "gpu_kernel_ms_total": round(gpu_total, 3),
        "gpu_kernel_ms_per_step": round(gpu_total / steps, 3),
        "by_phase_ms": {k: round(v, 3) for k, v in by_phase.most_common()},
        "top_kernels": [
            [name, round(total, 3), count, round(100 * total / gpu_total, 2)]
            for name, (total, count) in sorted(by_kernel.items(), key=lambda kv: -kv[1][0])[:40]
        ],
        "by_module_ms": top(by_module, 40),
        "by_module_launches": by_module_launches.most_common(40),
        "by_phase_module_ms": top(by_phase_module, 60),
        "by_module_kernel_ms": top(by_module_kernel, 80),
        "by_halo_or_modeling_frame_ms": top(by_halo_frame, 30),
        "host_syncs": {name: [round(total, 3), count] for name, (total, count) in syncs.items()},
        "host_sync_sites": top(sync_sites, 25),
        "top_cpu_ops_inclusive_ms": [
            [name, round(total, 3), count]
            for name, (total, count) in sorted(cpu_ops.items(), key=lambda kv: -kv[1][0])[:40]
        ],
        "kernel_launches": len(gpu),
        "idle_ms_by_next_launch": [
            [name, round(ms, 3), idle_counts[name]] for name, ms in idle_by_launch.most_common(30)
        ],
        "largest_idle_gaps_ms": [[round(ms, 3), name] for ms, name in largest_gaps[:20]],
    }


def _owner(frames: list[dict]) -> str:
    for frame in frames:
        match = OWNER_FILES.search(frame.get("filename", ""))
        if match:
            return f"{match.group(1)}:{frame.get('name')}"
    return frames[0].get("name", "?") if frames else "?"


def summarize_snapshot(path: Path) -> dict:
    with open(path, "rb") as handle:
        snapshot = pickle.load(handle)
    allocated_at_end = sum(
        block["size"]
        for segment in snapshot["segments"]
        for block in segment["blocks"]
        if block["state"] == "active_allocated"
    )
    reserved_at_end = sum(segment["total_size"] for segment in snapshot["segments"])
    trace = [e for device in snapshot["device_traces"] for e in device if e["action"] in ("alloc", "free_completed")]
    # Absolute allocated bytes after each event, walked back from the end state, so a truncated history still reads.
    delta = [e["size"] if e["action"] == "alloc" else -e["size"] for e in trace]
    absolute = [0] * len(trace)
    running = allocated_at_end
    for i in range(len(trace) - 1, -1, -1):
        absolute[i] = running
        running -= delta[i]
    if not trace:
        return {"snapshot": str(path), "allocated_at_end_gib": allocated_at_end / GIB, "events": 0}
    peak_index = max(range(len(trace)), key=absolute.__getitem__)
    live: dict[int, dict] = {}
    for e in trace[: peak_index + 1]:
        if e["action"] == "alloc":
            live[e["addr"]] = e
        else:
            live.pop(e["addr"], None)
    by_owner: Counter = Counter()
    by_owner_count: Counter = Counter()
    for e in live.values():
        owner = _owner(e.get("frames", []))
        by_owner[owner] += e["size"]
        by_owner_count[owner] += 1
    in_window = sum(e["size"] for e in live.values())
    return {
        "snapshot": str(path),
        "events": len(trace),
        "allocated_at_end_gib": round(allocated_at_end / GIB, 3),
        "reserved_at_end_gib": round(reserved_at_end / GIB, 3),
        "peak_allocated_in_window_gib": round(absolute[peak_index] / GIB, 3),
        "allocated_at_window_start_gib": round((absolute[0] - delta[0]) / GIB, 3),
        "live_at_peak_allocated_in_window_gib": round(in_window / GIB, 3),
        "live_at_peak_allocated_before_window_gib": round((absolute[peak_index] - in_window) / GIB, 3),
        "live_at_peak_by_owner_gib": [
            [owner, round(size / GIB, 3), by_owner_count[owner]] for owner, size in by_owner.most_common(30)
        ],
    }


def render_text(summary: dict) -> str:
    lines = []
    t = summary.get("trace_summary")
    if t:
        lines.append(
            f"profiled steps {t['profiled_steps']}, window {t['window_ms']:.0f} ms, GPU busy {t['gpu_busy_ms']:.0f} ms "
            f"(idle {100 * (t['gpu_idle_fraction'] or 0):.1f}%), kernels {t['kernel_launches']}"
        )
        lines.append("GPU ms by phase: " + ", ".join(f"{k} {v:.0f}" for k, v in t["by_phase_ms"].items()))
        lines.append("\nTop kernels (total ms, count, % of GPU time):")
        lines += [f"  {ms:10.1f}  {n:7d}  {pct:5.1f}%  {name}" for name, ms, n, pct in t["top_kernels"][:25]]
        lines.append(f"\nKernel launches by module ({t['profiled_steps']} steps):")
        lines += [f"  {n:10d}  {name}" for name, n in t["by_module_launches"][:30]]
        lines.append("\nGPU ms by phase | module:")
        lines += [f"  {ms:10.1f}  {name}" for name, ms in t["by_phase_module_ms"][:40]]
        lines.append("\nGPU ms by innermost toolkit or modeling frame:")
        lines += [f"  {ms:10.1f}  {name}" for name, ms in t["by_halo_or_modeling_frame_ms"][:20]]
        lines.append("\nHost syncs (ms, count): " + json.dumps(t["host_syncs"]))
        lines += [f"  {n:6d}  {site}" for site, n in t["host_sync_sites"][:15]]
        lines.append(f"\nDevice idle over {IDLE_GAP_US:.0f} us, ms by the launch that ended it (count):")
        lines += [f"  {ms:10.2f}  {n:6d}  {name}" for name, ms, n in t.get("idle_ms_by_next_launch", [])[:25]]
        lines.append("\nLargest idle gaps (ms):")
        lines += [f"  {ms:10.2f}  {name}" for ms, name in t.get("largest_idle_gaps_ms", [])[:15]]
        lines.append("\nTop CPU ops, inclusive ms (count):")
        lines += [f"  {ms:10.1f}  {n:7d}  {name}" for name, ms, n in t["top_cpu_ops_inclusive_ms"][:25]]
    m = summary.get("memory_summary")
    if m:
        lines.append(
            f"\nMemory snapshot: peak {m.get('peak_allocated_in_window_gib')} GiB allocated in the window, "
            f"{m.get('live_at_peak_allocated_before_window_gib')} GiB of it allocated before the window "
            f"(weights, LoRA, optimizer, ...), reserved at end {m.get('reserved_at_end_gib')} GiB"
        )
        lines += [f"  {gib:8.3f} GiB  {n:6d}  {owner}" for owner, gib, n in m.get("live_at_peak_by_owner_gib", [])]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = {"trace_summary": summarize_trace(args.trace, args.steps)}
    if args.snapshot and args.snapshot.exists():
        summary["memory_summary"] = summarize_snapshot(args.snapshot)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    text = render_text(summary)
    (args.out / "summary.txt").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
