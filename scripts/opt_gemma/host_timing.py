"""Host time of the per-step prelude around the clip on an EP run, unprofiled. ``run`` wraps the clip, the deferred
expert sweep, their parameter walks and the optimizer step with host timers, then runs ``scripts/training/sft.py``
in-process; in alternating blocks of steps the walks return what they built on the first step, so the step-time
difference between blocks is what a cached prelude would save. Rank 0 writes one JSON line per step. ``summarize``
reads that file back. ``run --verify`` instead checks every call of the cached classification and unwrap against the
uncached walk, by object and order, and raises on the first difference."""

from __future__ import annotations

import argparse
import atexit
import functools
import json
import os
import runpy
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from torch.distributed.tensor import DTensor

from halo.models.introspection.unwrapping import unwrap_framework_wrappers
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.parallelism import grad_clipping
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from halo.trainers.parallelism.grad_sync import GradientSyncMixin

SFT = Path(__file__).resolve().parents[1] / "training" / "sft.py"


class _Recorder:
    def __init__(self, out: Path | None, block: int):
        self.out, self.block = out, block
        self.step, self.entered, self.totals = -1, None, Counter()
        self.memo: dict[str, object] = {}

    @property
    def cached(self) -> bool:
        return self.step >= 0 and (self.step // self.block) % 2 == 1

    def begin_step(self) -> None:
        """Called at each clip's entry, once per optimizer step: closes the previous step's record."""
        now = time.perf_counter_ns()
        if self.entered is not None and self.out is not None:
            record = {"step": self.step, "cached": self.cached, "wall_ms": (now - self.entered) / 1e6}
            record |= {name: ns / 1e6 for name, ns in sorted(self.totals.items())}
            with self.out.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
        self.step += 1
        self.entered, self.totals = now, Counter()

    def timed(self, name: str, fn):
        @functools.wraps(fn)
        def run(*args, **kwargs):
            start = time.perf_counter_ns()
            try:
                return fn(*args, **kwargs)
            finally:
                self.totals[name] += time.perf_counter_ns() - start

        return run

    def memoized(self, name: str, fn):
        """``fn`` timed, answering from its first result on a cached step."""

        def run(*args, **kwargs):
            if self.cached and name in self.memo:
                return self.memo[name]
            result = fn(*args, **kwargs)
            self.memo[name] = result
            return result

        return self.timed(name, run)


def _bucket_plan(recorder: _Recorder, original):
    """``_bucket_grad_shards`` answering from a (param, bucket) plan built on the first step: the same shards in the
    same order, without the per-parameter id-set lookups."""

    def run(self, params):
        if recorder.cached and "bucket_plan" in recorder.memo:
            shards = {name: [] for name in recorder.memo["bucket_names"]}
            for param, bucket in recorder.memo["bucket_plan"]:
                grad = param.grad
                if grad is not None:
                    shards[bucket].append(grad._local_tensor if isinstance(grad, DTensor) else grad)
            return shards
        shards = original(self, params)
        bucket_of = {id(shard): name for name, bucket in shards.items() for shard in bucket}
        plan = []
        for param in params:
            grad = param.grad
            if grad is not None:
                plan.append((param, bucket_of[id(grad._local_tensor if isinstance(grad, DTensor) else grad)]))
        recorder.memo["bucket_plan"], recorder.memo["bucket_names"] = plan, list(shards)
        return shards

    return recorder.timed("bucket_grad_shards", run)


def _install(recorder: _Recorder) -> None:
    original_clip = GradientClippingMixin._global_norm_clip

    def global_norm_clip(self, path, sync, *, defer_to_optimizer):
        clip = original_clip(self, path, sync, defer_to_optimizer=defer_to_optimizer)

        def clip_grad_norm_(parameters, max_norm, norm_type=2):
            recorder.begin_step()
            return recorder.timed("clip_total", clip)(parameters, max_norm, norm_type)

        return clip_grad_norm_

    GradientClippingMixin._global_norm_clip = global_norm_clip
    grad_clipping.trainable_clip_params = recorder.memoized(
        "trainable_clip_params", grad_clipping.trainable_clip_params
    )
    GradientClippingMixin._compute_global_grad_norm = recorder.timed(
        "global_grad_norm", GradientClippingMixin._compute_global_grad_norm
    )
    GradientClippingMixin._bucket_grad_shards = _bucket_plan(recorder, GradientClippingMixin._bucket_grad_shards)
    GradientClippingMixin._grad_scale_deferring_optimizer = recorder.memoized(
        "deferring_optimizer", GradientClippingMixin._grad_scale_deferring_optimizer
    )
    GradientSyncMixin._run_deferred_grad_sweep = recorder.timed(
        "deferred_sweep", GradientSyncMixin._run_deferred_grad_sweep
    )
    GradientSyncMixin._classify_deferred_params = recorder.memoized(
        "classify_deferred_params", GradientSyncMixin._classify_deferred_params
    )
    GradientSyncMixin._finish_fsdp2_backward = recorder.timed(
        "finish_fsdp2_backward", GradientSyncMixin._finish_fsdp2_backward
    )
    DistributedTrainerMixin._top_level_model = recorder.timed(
        "top_level_model", DistributedTrainerMixin._top_level_model
    )
    AdamWBF16.step = recorder.timed("optimizer_step", AdamWBF16.step)


def _uncached_classes(trainer, model, ep_cfg) -> tuple[list, list, list]:
    """The classification as the sweep computed it before the cache: one walk over the trainable parameters."""
    expert_ids, ep_ids = trainer._get_sharded_expert_param_ids(), trainer._get_ep_param_ids()
    expert, world, replica = [], [], []
    for _name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) in expert_ids:
            expert.append(param)
        elif id(param) in ep_ids or not isinstance(param.data, DTensor):
            world.append(param)
        elif ep_cfg.is_deferred_dp:
            replica.append(param)
    return expert, world, replica


def _install_verify(is_rank0: bool) -> None:
    counts = Counter()
    cached_classes = GradientSyncMixin._classify_deferred_params
    cached_top = DistributedTrainerMixin._top_level_model

    def classify(self, ep_cfg):
        got = cached_classes(self, ep_cfg)
        want = _uncached_classes(self, unwrap_framework_wrappers(self.model), ep_cfg)
        for kind, a, b in zip(("expert", "world", "replica"), got, want, strict=True):
            if len(a) != len(b) or any(x is not y for x, y in zip(a, b, strict=True)):
                raise RuntimeError(f"cached {kind} class differs from the uncached walk: {len(a)} vs {len(b)}")
        counts["classify"] += 1
        counts["params"] = sum(len(group) for group in got)
        return got

    def top_level(self):
        got = cached_top(self)
        if got is not unwrap_framework_wrappers(self.model):
            raise RuntimeError("the memoized top-level model is not the object a fresh unwrap returns")
        counts["top_level_model"] += 1
        return got

    GradientSyncMixin._classify_deferred_params = classify
    DistributedTrainerMixin._top_level_model = top_level
    if is_rank0:
        atexit.register(lambda: print(f"PRELUDE_CACHE_VERIFIED {json.dumps(dict(counts))}", flush=True))


def _summarize(path: Path, skip: int) -> dict:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    records = [r for r in records if r["step"] >= skip]
    summary = {}
    for cached in (False, True):
        rows = [r for r in records if r["cached"] is cached]
        if not rows:
            continue
        names = sorted({k for r in rows for k in r} - {"step", "cached"})
        summary["cached" if cached else "uncached"] = {
            "steps": len(rows),
            **{name: round(statistics.median(r.get(name, 0.0) for r in rows), 3) for name in names},
        }
    if len(summary) == 2:
        saved = summary["uncached"]["wall_ms"] - summary["cached"]["wall_ms"]
        summary["wall_saved_ms"] = round(saved, 3)
        summary["wall_saved_pct"] = round(100 * saved / summary["uncached"]["wall_ms"], 2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="sft.py's arguments follow '--'")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--block", type=int, default=4, help="steps per cached or uncached block")
    run.add_argument("--verify", action="store_true", help="check the cached prelude against the uncached walk")
    run.add_argument("sft_args", nargs=argparse.REMAINDER)
    summarize = sub.add_parser("summarize")
    summarize.add_argument("log", type=Path)
    summarize.add_argument("--skip", type=int, default=4, help="warm-up steps left out")
    args = parser.parse_args()
    if args.command == "summarize":
        print(json.dumps(_summarize(args.log, args.skip), indent=1))
        return
    sft_args = args.sft_args[1:] if args.sft_args[:1] == ["--"] else args.sft_args
    is_rank0 = os.environ.get("RANK", "0") == "0"
    if is_rank0:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("")
    if args.verify:
        _install_verify(is_rank0)
    else:
        _install(_Recorder(args.out if is_rank0 else None, args.block))
    sys.argv = [str(SFT), *sft_args]
    runpy.run_path(str(SFT), run_name="__main__")


if __name__ == "__main__":
    main()
