"""Time the attention-residual kernels (``halo/kernels/attention_residual.py``) at Inkling-2-Mini's shapes on one GPU,
forward and backward apart, across launch options, against the eager matmuls; prints one line per variant.

    python scripts/opt_inkling/bench_attention_residual.py"""

from __future__ import annotations

import itertools

import torch
import triton

from halo.kernels import attention_residual as kernels

TOKENS, HIDDEN = 8192, 2304
# (label, finished blocks, partial dtype, queries): a sliding layer's MLP input, a full layer's attention input,
# the final residual and a looped layer's message read.
CASES = (
    ("mlp_input", 3, torch.float32, 1),
    ("attention_input_full", 3, torch.bfloat16, 3),
    ("final_input", 4, torch.bfloat16, 1),
    ("message_read", 1, torch.bfloat16, 4),
)


def _inputs(blocks: int, partial_dtype: torch.dtype, num_queries: int):
    block_states = torch.randn(1, TOKENS, blocks, HIDDEN, device="cuda", dtype=torch.bfloat16).requires_grad_()
    partial = torch.randn(1, TOKENS, HIDDEN, device="cuda", dtype=partial_dtype).requires_grad_()
    queries = torch.randn(num_queries, HIDDEN, device="cuda")
    return block_states, partial, queries


def _time(fn) -> float:
    return triton.testing.do_bench(fn, warmup=10, rep=50) * 1e3


def _fwd_bwd(forward, block_states, partial, grad) -> tuple[float, float]:
    out = forward()
    return _time(forward), _time(lambda: torch.autograd.grad(out, (block_states, partial), grad, retain_graph=True))


def _bench_case(label: str, blocks: int, partial_dtype: torch.dtype, num_queries: int) -> None:
    block_states, partial, queries = _inputs(blocks, partial_dtype, num_queries)
    grad = torch.randn(1, TOKENS, num_queries, HIDDEN, device="cuda")
    eager_fwd, eager_bwd = _fwd_bwd(
        lambda: kernels.attention_residual_eager(block_states, partial, queries, 1e-6), block_states, partial, grad
    )
    floor = (blocks * 2 + partial.element_size()) * HIDDEN * TOKENS / 7.7e12 * 1e6
    print(f"{label}: eager fwd {eager_fwd:.0f} us bwd {eager_bwd:.0f} us; one read of the states {floor:.0f} us")
    for block_h, fwd_warps, bwd_warps in itertools.product((128, 256, 512), (1, 2, 4, 8), (1, 2, 4, 8)):
        kernels._BLOCK_H, kernels._FWD_WARPS, kernels._BWD_WARPS = block_h, fwd_warps, bwd_warps
        fwd, bwd = _fwd_bwd(
            lambda: kernels._AttentionResidual.apply(block_states, partial, queries, 1e-6), block_states, partial, grad
        )
        print(f"  BLOCK_H {block_h:4d} warps fwd {fwd_warps} bwd {bwd_warps}: fwd {fwd:6.0f} us bwd {bwd:6.0f} us")


def main() -> None:
    for case in CASES:
        _bench_case(*case)


if __name__ == "__main__":
    main()
