"""Time the relative-attention kernel's three passes apart at Inkling-2-Mini's attention shapes on one GPU, one launch
config swept at a time with the other two at the shipped ones: the forward, the key/value-gradient kernel and the
query-gradient kernel. Each config's output and gradients are checked against the shipped config's first.

    python scripts/opt_inkling/sweep_relative_attention.py --seq 4096 --seq 16384"""

from __future__ import annotations

import argparse

import torch
import triton

from halo.kernels import relative_attention as kernel
from halo.models.attention import inkling2_relative_flex as flex

HEADS, KV_HEADS, HEAD_DIM, EXTENT, WINDOW, D_REL = 24, 8, 128, 1024, 1024, 16
# (queries, keys, warps, stages) per pass.
CANDIDATES = {
    "forward": (
        (128, 64, 8, 3),
        (128, 64, 8, 2),
        (128, 64, 8, 4),
        (64, 64, 4, 3),
        (64, 64, 4, 2),
        (128, 32, 4, 3),
        (64, 32, 4, 3),
        (32, 64, 4, 3),
    ),
    "key_value_grads": (
        (64, 64, 4, 2),
        (64, 64, 4, 3),
        (32, 64, 4, 2),
        (32, 64, 4, 3),
        (64, 64, 8, 2),
        (128, 64, 8, 2),
        (32, 128, 8, 2),
        (64, 128, 8, 2),
        (16, 64, 4, 3),
        (32, 32, 4, 2),
        (32, 32, 4, 3),
        (64, 32, 4, 2),
        (16, 32, 4, 2),
    ),
    "query_grads": (
        (128, 64, 8, 3),
        (128, 64, 8, 2),
        (64, 64, 4, 3),
        (128, 32, 8, 3),
        (64, 128, 8, 2),
        (64, 64, 4, 2),
        (64, 32, 4, 3),
        (32, 64, 4, 3),
        (32, 32, 4, 2),
    ),
}


def _inputs(seq: int, window: int | None):
    generator = torch.Generator(device="cuda").manual_seed(0)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=generator)

    # The layers hand the kernel transposed views of [batch, length, heads, head_dim].
    query = randn(1, seq, HEADS, HEAD_DIM).transpose(1, 2).requires_grad_()
    key = randn(1, seq, KV_HEADS, HEAD_DIM).transpose(1, 2).requires_grad_()
    value = randn(1, seq, KV_HEADS, HEAD_DIM).transpose(1, 2).requires_grad_()
    states = randn(1, seq, HEADS, D_REL).requires_grad_()
    # Frozen, as on the row: the backward computes no projection gradient.
    projection = randn(D_REL, EXTENT) * D_REL**-0.5
    sinks = randn(1, HEADS, seq, 1).requires_grad_()
    positions = torch.arange(seq, device="cuda").unsqueeze(0)
    first = flex._first_keys(positions, window, 1, seq).contiguous()
    return (query, key, value, states, sinks), projection, first


def _call(tensors, projection, first):
    query, key, value, states, sinks = tensors
    return kernel.relative_attention(query, key, value, states, projection, sinks, first, None, HEAD_DIM**-0.5)


def _results(tensors, projection, first, dout):
    out = _call(tensors, projection, first)
    grads = torch.autograd.grad(out, tensors, dout)
    return (out, *grads)


def _time_pass(name: str, tensors, projection, first, dout) -> float:
    if name == "forward":
        with torch.no_grad():
            return triton.testing.do_bench(lambda: _call(tensors, projection, first), warmup=5, rep=40)
    out = _call(tensors, projection, first)
    # The whole backward; the other two passes run their shipped configs in every row.
    return triton.testing.do_bench(
        lambda: torch.autograd.grad(out, tensors, dout, retain_graph=True), warmup=5, rep=40
    )


def _sweep(seq: int, window: int | None, passes: list[str]) -> None:
    kind = "sliding" if window else "full"
    tensors, projection, first = _inputs(seq, window)
    dout = torch.randn_like(tensors[0].transpose(1, 2))
    shipped = kernel._CONFIGS
    reference = _results(tensors, projection, first, dout)
    for name in passes:
        candidates = CANDIDATES[name]
        for candidate in candidates:
            kernel._CONFIGS = shipped._replace(**{name: kernel.LaunchConfig(*candidate)})
            label = f"seq {seq:>6} {kind:<7} {name:<15} {candidate!s:<18}"
            try:
                got = _results(tensors, projection, first, dout)
                error = max(
                    ((g.float() - r.float()).norm() / r.float().norm()).item()
                    for g, r in zip(got, reference, strict=True)
                )
                ms = _time_pass(name, tensors, projection, first, dout)
                print(f"{label} {ms:8.3f} ms  max rel diff vs shipped {error:.1e}", flush=True)
            except Exception as error:  # noqa: BLE001 - a config that does not compile is a result of the sweep
                print(f"{label} failed: {type(error).__name__}: {str(error).splitlines()[0][:100]}", flush=True)
            finally:
                kernel._CONFIGS = shipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seq", type=int, action="append")
    parser.add_argument("--passes", default=",".join(CANDIDATES), help="comma-separated passes to sweep")
    args = parser.parse_args()
    print(torch.__version__, triton.__version__, torch.cuda.get_device_name(), flush=True)
    for seq in args.seq or (1024, 2048, 4096, 8192, 16384):
        for window in (None, WINDOW):
            _sweep(seq, window, args.passes.split(","))


if __name__ == "__main__":
    main()
