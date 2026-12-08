"""Gemma 4's sliding-window FlexAttention (16 query heads, 8 K/V heads, head_dim 256, window 1,024) on one GPU through
``sdpa_flex_sliding``'s own block mask, under a sweep of forward and backward ``kernel_options``. Prints forward and
forward+backward milliseconds per candidate; a candidate that fails to build is recorded with its error."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch._dynamo
from torch.nn.attention.flex_attention import flex_attention

from halo.models.attention.sdpa_flex_sliding import row_block_masks

HEADS, KV_HEADS, HEAD_DIM, WINDOW = 16, 8, 256, 1024
# FlexAttention's block-sparsity tile, which the block mask pads each side to.
TILE = 128
# The sweep's fastest H200 tiles, checked against the defaults by --check.
SM90_CANDIDATE = {
    "BLOCK_M": 128,
    "BLOCK_N": 64,
    "BLOCK_M1": 64,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 64,
    "num_warps": 8,
    "num_stages": 2,
}

FWD = (
    None,  # the arch default
    (64, 32, 3, 4),
    (64, 64, 2, 4),
    (64, 64, 3, 4),
    (64, 64, 2, 8),
    (128, 32, 2, 8),
    (128, 32, 3, 8),
    (128, 64, 2, 8),
    (128, 64, 1, 8),
    (128, 128, 1, 8),
    (64, 32, 4, 4),
)
# Backward tiles as M1, N1, M2, N2, stages, warps; the kernel asserts N1 divisible by M1 and M2 by N2.
BWD = (
    None,
    (64, 64, 64, 64, 2, 4),
    (64, 64, 64, 64, 1, 8),
    (64, 64, 64, 64, 2, 8),
    (32, 64, 64, 32, 2, 4),
    (32, 64, 64, 32, 1, 4),
    (32, 64, 64, 32, 2, 8),
    (32, 64, 64, 32, 3, 4),
    (32, 32, 32, 32, 2, 4),
    (32, 128, 128, 32, 1, 8),
    (64, 128, 128, 64, 1, 8),
    (16, 64, 64, 16, 3, 4),
)


def _fwd_options(config):
    if config is None:
        return {}
    block_m, block_n, stages, warps = config
    return {"fwd_BLOCK_M": block_m, "fwd_BLOCK_N": block_n, "fwd_num_stages": stages, "fwd_num_warps": warps}


def _bwd_options(config):
    if config is None:
        return {}
    m1, n1, m2, n2, stages, warps = config
    return {
        "bwd_BLOCK_M1": m1,
        "bwd_BLOCK_N1": n1,
        "bwd_BLOCK_M2": m2,
        "bwd_BLOCK_N2": n2,
        "bwd_num_stages": stages,
        "bwd_num_warps": warps,
    }


def _sliding_mask(seq, documents=(1,)):
    """The sliding causal mask over a row packed with documents of these relative lengths."""
    positions = torch.arange(seq, device="cuda")
    bounds = torch.tensor(documents, dtype=torch.float64).cumsum(0) / sum(documents) * seq
    document = torch.bucketize(positions, bounds.round().long().to("cuda"), right=True)
    same = document[None] == document[:, None]
    return same & (positions[None] <= positions[:, None]) & (positions[:, None] - positions[None] < WINDOW)


def _inputs(seq, mask=None):
    mask = _sliding_mask(seq) if mask is None else mask
    (block_mask,) = row_block_masks(mask[None, None])
    shape_q, shape_kv = (1, HEADS, seq, HEAD_DIM), (1, KV_HEADS, seq, HEAD_DIM)
    q = torch.randn(shape_q, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(shape_kv, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(shape_kv, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    return q, k, v, block_mask


def _time(step, repeats):
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        step()
        stop.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(stop))
    return round(sorted(times)[len(times) // 2], 3)


def _measure(compiled, options, seq, repeats, backward):
    q, k, v, block_mask = _inputs(seq)

    def run():
        return compiled(q, k, v, block_mask=block_mask, scale=1.0, enable_gqa=True, kernel_options=options or None)

    if not backward:
        with torch.no_grad():
            return _time(run, repeats)
    grad = torch.randn_like(q)
    return _time(lambda: run().backward(grad), repeats)


def _reference(q, k, v, mask):
    """fp32 SDPA over the same mask, its key/value heads repeated for the query groups."""
    groups = HEADS // KV_HEADS
    qf, kf, vf = (t.detach().float().requires_grad_() for t in (q, k, v))
    out = torch.nn.functional.scaled_dot_product_attention(
        qf, kf.repeat_interleave(groups, 1), vf.repeat_interleave(groups, 1), attn_mask=mask, scale=1.0
    )
    return out, (qf, kf, vf)


def _rel(value, ref):
    return round(((value.float() - ref.float()).norm() / ref.float().norm()).item(), 6)


def _check(compiled, configs, seq, documents):
    """Each tile set's output and gradients against the fp32 reference, and against the first set's, as relative
    Frobenius errors. Scaled inputs keep the softmax as peaked as a trained model's normalized q/k."""
    mask = _sliding_mask(seq, documents)
    q, k, v, block_mask = _inputs(seq, mask)
    with torch.no_grad():
        q.mul_(0.25)
        k.mul_(0.25)
    grad = torch.randn_like(q)
    ref_out, ref_inputs = _reference(q, k, v, mask)
    ref_out.backward(grad.float())
    rows, first = [], None
    for label, options in configs:
        for t in (q, k, v):
            t.grad = None
        # The block mask covers whole tiles, so a length off the tile edge pads its rows as the attention does.
        padded = (torch.nn.functional.pad(t, (0, 0, 0, -seq % TILE)) for t in (q, k, v))
        out = compiled(*padded, block_mask=block_mask, scale=1.0, enable_gqa=True, kernel_options=options or None)
        out = out[:, :, :seq]
        out.backward(grad)
        got = {"out": out.detach(), **{f"d{n}": t.grad.clone() for n, t in zip("qkv", (q, k, v), strict=True)}}
        refs = {"out": ref_out, **{f"d{n}": r.grad for n, r in zip("qkv", ref_inputs, strict=True)}}
        row = {"config": label, "seq": seq, "documents": list(documents)}
        row |= {f"{name}_vs_fp32": _rel(value, refs[name]) for name, value in got.items()}
        if first is not None:
            row |= {f"{name}_vs_{configs[0][0]}": _rel(value, first[name]) for name, value in got.items()}
        first = first or got
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seq", type=int, action="append", required=True)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--top", type=int, default=3, help="best forward and backward candidates re-run per length")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="only compare the shipped tiles' numerics with fp32")
    args = parser.parse_args()
    torch._dynamo.config.cache_size_limit = 4096
    torch._dynamo.config.recompile_limit = 4096
    torch._dynamo.config.accumulated_recompile_limit = 1 << 20
    compiled = torch.compile(flex_attention, dynamic=True)
    torch.manual_seed(0)
    sweep_seq = args.seq[0]
    results = {"torch": torch.__version__, "device": torch.cuda.get_device_name(), "fwd": [], "bwd": [], "lengths": []}
    if args.check:
        configs = [("default", None), ("sm90", SM90_CANDIDATE)]
        layouts = ((1,), (5, 3, 7, 2, 11, 1))
        results["check"] = [
            row for seq in args.seq for docs in layouts for row in _check(compiled, configs, seq, docs)
        ]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1) + "\n")
        return

    for config in FWD:
        entry = {"config": config}
        try:
            entry["fwd_ms"] = _measure(compiled, _fwd_options(config), sweep_seq, args.repeats, backward=False)
        except Exception as error:  # a tile past shared memory fails to build
            entry["error"] = f"{type(error).__name__}: {str(error)[:300]}"
        print(json.dumps(entry), flush=True)
        results["fwd"].append(entry)
    for config in BWD:
        entry = {"config": config}
        try:
            entry["fwd_bwd_ms"] = _measure(compiled, _bwd_options(config), sweep_seq, args.repeats, backward=True)
        except Exception as error:
            entry["error"] = f"{type(error).__name__}: {str(error)[:300]}"
        print(json.dumps(entry), flush=True)
        results["bwd"].append(entry)

    best_fwd = [e["config"] for e in sorted((e for e in results["fwd"] if "fwd_ms" in e), key=lambda e: e["fwd_ms"])]
    best_bwd = [
        e["config"] for e in sorted((e for e in results["bwd"] if "fwd_bwd_ms" in e), key=lambda e: e["fwd_bwd_ms"])
    ]
    candidates = [(None, None)] + [(f, b) for f in best_fwd[: args.top] for b in best_bwd[: args.top]]
    for seq in args.seq:
        for fwd, bwd in dict.fromkeys(candidates):
            options = {**_fwd_options(fwd), **_bwd_options(bwd)}
            entry = {"seq": seq, "fwd": fwd, "bwd": bwd}
            try:
                entry["fwd_ms"] = _measure(compiled, options, seq, args.repeats, backward=False)
                entry["fwd_bwd_ms"] = _measure(compiled, options, seq, args.repeats, backward=True)
            except Exception as error:
                entry["error"] = f"{type(error).__name__}: {str(error)[:300]}"
            print(json.dumps(entry), flush=True)
            results["lengths"].append(entry)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
