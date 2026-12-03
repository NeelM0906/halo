#!/usr/bin/env python
"""Inkling 2's attention residuals on the fused kernel against upstream's, which transformers 5.24 runs as the eager
attention: the block residual at Inkling-2-Small's width (4608) over the eight finished blocks of the final residual,
8,192 tokens, one and three queries, peaking no higher in its forward and backward; and Inkling-2-Mini's message read
(2304, four queries) over a slice of the previous pass's block states, with the queries' gradient."""

import time
from types import SimpleNamespace

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    _message_attention_residual_forward,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN, BLOCKS, TOKENS = 4608, 8, 8192
MINI_HIDDEN, MINI_LOOP_LAYERS = 2304, 12


def _scored(forward, module, block_states, partial, probe):
    """``(outputs, input gradients, seconds, peak GiB above the inputs)`` of one forward and backward."""
    block_states.grad = partial.grad = module.query.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    outputs = forward(module, block_states, partial)
    (outputs * probe).sum().backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    query_grad = None if module.query.grad is None else module.query.grad.clone()
    return outputs.detach(), (block_states.grad.float(), partial.grad.clone(), query_grad), seconds, peak


def _upstream_and_toolkit(upstream_forward, toolkit_forward, module, block_states, partial, probe) -> tuple:
    runs = {}
    for name, forward in (("upstream", upstream_forward), ("toolkit", toolkit_forward)):
        _scored(forward, module, block_states, partial, probe)
        runs[name] = _scored(forward, module, block_states, partial, probe)
    return runs["upstream"], runs["toolkit"]


def _assert_query_grads_close(toolkit: torch.Tensor, upstream: torch.Tensor) -> None:
    """The queries' gradient sums over every position, so it is held to its own scale."""
    scale = upstream.abs().max()
    torch.testing.assert_close(toolkit / scale, upstream / scale, rtol=0, atol=1e-4)


def check_matches_upstream_in_no_more_memory(num_queries: int) -> None:
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(num_queries)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    # The decoder hands the finished blocks in the run dtype and the partial block in fp32.
    block_states = torch.randn(
        1, TOKENS, BLOCKS, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    partial = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator).requires_grad_()
    probe = torch.randn(num_queries, 1, TOKENS, HIDDEN, device=DEV, generator=generator)
    upstream, toolkit = _upstream_and_toolkit(
        lambda *args: torch.stack(UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD(*args)),
        lambda *args: torch.stack(_block_attention_residual_forward(*args)),
        module,
        block_states,
        partial,
        probe,
    )
    log(
        f"  {num_queries} queries, {TOKENS:,} tokens fwd+bwd: upstream {upstream[2] * 1e3:.1f} ms / {upstream[3]:.2f} "
        f"GiB peak, toolkit {toolkit[2] * 1e3:.1f} ms / {toolkit[3]:.2f} GiB peak"
    )
    torch.testing.assert_close(toolkit[0], upstream[0], rtol=1e-4, atol=1e-4)
    # The block states' gradient is bf16: the two fp32 sums round to neighbouring values.
    torch.testing.assert_close(toolkit[1][0], upstream[1][0], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(toolkit[1][1], upstream[1][1], rtol=1e-4, atol=1e-4)
    _assert_query_grads_close(toolkit[1][2], upstream[1][2])
    assert toolkit[3] <= upstream[3], f"the toolkit residual peaks at {toolkit[3]:.2f} GiB, upstream {upstream[3]:.2f}"


def check_message_read_matches_upstream() -> None:
    """The previous pass's blocks are a slice of the block stack, read in place; the queries train here."""
    config = SimpleNamespace(
        hidden_size=MINI_HIDDEN, loop_layer_index_start=6, loop_layer_index_end=6 + MINI_LOOP_LAYERS
    )
    config._attn_implementation = "eager"
    module = loop_modeling.Inkling2LoopMessageAttentionResidual(config).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(4)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    stack = torch.randn(1, TOKENS, 3, MINI_HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator)
    block_states = stack[..., 1:, :].detach().requires_grad_()
    sliced = stack.detach().requires_grad_()
    partial = torch.randn(1, TOKENS, MINI_HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator)
    partial.requires_grad_()
    probe = torch.randn(1, TOKENS, 4, MINI_HIDDEN, device=DEV, generator=generator)
    loop_layer = MINI_LOOP_LAYERS - 1
    upstream, toolkit = _upstream_and_toolkit(
        lambda m, b, p: UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD(m, b, p, loop_layer),
        lambda m, b, p: _message_attention_residual_forward(m, b, p, loop_layer),
        module,
        block_states,
        partial,
        probe,
    )
    log(
        f"  message read, {TOKENS:,} tokens fwd+bwd: upstream {upstream[2] * 1e3:.1f} ms / {upstream[3]:.2f} GiB "
        f"peak, toolkit {toolkit[2] * 1e3:.1f} ms / {toolkit[3]:.2f} GiB peak"
    )
    torch.testing.assert_close(toolkit[0], upstream[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(toolkit[1][0], upstream[1][0], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(toolkit[1][1].float(), upstream[1][1].float(), rtol=1e-2, atol=2e-2)
    _assert_query_grads_close(toolkit[1][2], upstream[1][2])
    assert toolkit[3] <= upstream[3], f"the toolkit read peaks at {toolkit[3]:.2f} GiB, upstream {upstream[3]:.2f}"
    # Through the slice: the gradient lands in the stack's last two blocks only.
    _message_attention_residual_forward(module, sliced[..., 1:, :], partial, loop_layer).sum().backward()
    assert sliced.grad[..., 0, :].abs().max() == 0 and sliced.grad[..., 1:, :].abs().max() > 0


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "one_query", lambda: check_matches_upstream_in_no_more_memory(1))
    record_check(checks, "three_queries", lambda: check_matches_upstream_in_no_more_memory(3))
    record_check(checks, "message_read", check_message_read_matches_upstream)
    return {"checks": checks}


if __name__ == "__main__":
    run()
