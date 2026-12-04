"""Gemma 4's RMSNorm shapes on one GPU: torch's fused ``F.rms_norm`` against Halo's Triton kernel, forward+backward
milliseconds and how far each output and gradient sits from an fp64 reference. Also sweeps the backward's programs
per SM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from halo.kernels import rms_norm as rms_norm_module
from halo.kernels.rms_norm import fused_rms_norm

EPS = 1e-6
# (name, rows, width, weighted): the hidden norms at 4,096 tokens, the router's weightless one, and the per-head
# q/k/v norms of the sliding (16 x 256, 8 x 256) and global (16 x 512, 2 x 512) layers.
SHAPES = (
    ("hidden", 4096, 2816, True),
    ("hidden_unweighted", 4096, 2816, False),
    ("q_sliding", 4096 * 16, 256, True),
    ("k_sliding", 4096 * 8, 256, True),
    ("v_sliding", 4096 * 8, 256, False),
    ("q_global", 4096 * 16, 512, True),
    ("k_global", 4096 * 2, 512, True),
)


def native(hidden, weight):
    return F.rms_norm(hidden, (hidden.shape[-1],), weight, EPS)


def fused(hidden, weight):
    return fused_rms_norm(hidden, weight, EPS)


def reference(hidden, weight):
    h = hidden.double()
    out = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS)
    return out if weight is None else out * weight.double()


def _grads(fn, hidden, weight, grad_out):
    h = hidden.detach().requires_grad_()
    w = None if weight is None else weight.detach().requires_grad_()
    out = fn(h, w)
    out.backward(grad_out.to(out.dtype))
    return out.detach().double(), h.grad.double(), None if w is None else w.grad.double()


def _time(fn, hidden, weight, grad_out, repeats):
    h = hidden.detach().requires_grad_()
    w = None if weight is None else weight.detach().requires_grad_()
    for _ in range(3):
        fn(h, w).backward(grad_out)
    times = []
    for _ in range(repeats):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn(h, w).backward(grad_out)
        stop.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(stop))
    return sorted(times)[len(times) // 2] * 1000


def _rel(value, ref):
    if value is None:
        return None
    return ((value - ref).norm() / ref.norm().clamp_min(1e-30)).item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--programs-per-sm", type=int, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(0)
    rows = []
    for name, n_rows, width, weighted in SHAPES:
        hidden = torch.randn(n_rows, width, device="cuda", dtype=torch.bfloat16) * 3
        weight = (torch.randn(width, device="cuda") * 0.5 + 1).to(torch.bfloat16) if weighted else None
        grad_out = torch.randn(n_rows, width, device="cuda", dtype=torch.bfloat16)
        ref_out, ref_dh, ref_dw = _grads(reference, hidden, weight, grad_out)
        row = {"shape": name, "rows": n_rows, "width": width, "weighted": weighted}
        for label, fn in (("native", native), ("fused", fused)):
            out, dh, dw = _grads(fn, hidden, weight, grad_out)
            row[f"{label}_us"] = round(_time(fn, hidden, weight, grad_out, args.repeats), 1)
            row[f"{label}_err"] = {"out": _rel(out, ref_out), "dh": _rel(dh, ref_dh), "dw": _rel(dw, ref_dw)}
        default_programs = rms_norm_module._BWD_PROGRAMS_PER_SM
        for programs in args.programs_per_sm:
            rms_norm_module._BWD_PROGRAMS_PER_SM = programs
            row[f"fused_us_p{programs}"] = round(_time(fused, hidden, weight, grad_out, args.repeats), 1)
        rms_norm_module._BWD_PROGRAMS_PER_SM = default_programs
        print(json.dumps(row), flush=True)
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
