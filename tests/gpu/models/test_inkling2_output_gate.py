#!/usr/bin/env python
"""Inkling 2's gated output projection on the sigmoid-gate kernel (``halo/kernels/sigmoid_gate.py``) at
Inkling-2-Mini's width (24 heads of 128 into 2,304), 4,099 tokens in bf16: the patched forward's output and the
gradients of the attention output, the layer input and both projections match upstream's eager gate to within bf16
rounding, and the gate's backward is bitwise repeatable."""

from types import SimpleNamespace

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
HIDDEN, HEADS, HEAD_DIM, TOKENS = 2304, 24, 128, 4099


def _upstream(projection, attn_output, hidden_states):
    gate = torch.sigmoid(projection.gate_proj(hidden_states).float())
    return projection.linear((attn_output.float() * gate).to(attn_output.dtype))


def _scored(forward, projection, attn_output, hidden_states, probe):
    attn_output.grad = hidden_states.grad = None
    projection.zero_grad(set_to_none=True)
    (forward(projection, attn_output, hidden_states).float() * probe).sum().backward()
    grads = {name: param.grad.float() for name, param in projection.named_parameters()}
    return attn_output.grad.float(), hidden_states.grad.float(), grads


def _inputs():
    generator = torch.Generator(device=DEV).manual_seed(0)
    config = SimpleNamespace(hidden_size=HIDDEN)
    projection = loop_modeling.Inkling2LoopGatedOutputProjection(config, HEADS, HEAD_DIM).to(DEV)
    for param in projection.parameters():
        torch.nn.init.normal_(param, std=param.shape[-1] ** -0.5, generator=generator)
    projection = projection.to(torch.bfloat16)
    attn_output = torch.randn(1, TOKENS, HEADS * HEAD_DIM, device=DEV, generator=generator, dtype=torch.bfloat16)
    hidden_states = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator, dtype=torch.bfloat16)
    probe = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator)
    return projection, attn_output.requires_grad_(), hidden_states.requires_grad_(), probe


def check_matches_upstream() -> None:
    projection, attn_output, hidden_states, probe = _inputs()
    with torch.no_grad():
        torch.testing.assert_close(
            projection(attn_output, hidden_states), _upstream(projection, attn_output, hidden_states), rtol=1e-2,
            atol=1e-2,
        )  # fmt: skip
    want = _scored(_upstream, projection, attn_output, hidden_states, probe)
    got = _scored(lambda p, a, h: p(a, h), projection, attn_output, hidden_states, probe)
    for label, g, w in (("attn_output", got[0], want[0]), ("hidden_states", got[1], want[1])):
        scale = w.abs().max()
        torch.testing.assert_close(g / scale, w / scale, rtol=0, atol=1e-2, msg=f"{label} gradient")
    for name, grad in want[2].items():
        scale = grad.abs().max()
        torch.testing.assert_close(got[2][name] / scale, grad / scale, rtol=0, atol=1e-2, msg=f"{name} gradient")


def check_backward_repeatable() -> None:
    projection, attn_output, hidden_states, probe = _inputs()
    runs = [_scored(lambda p, a, h: p(a, h), projection, attn_output, hidden_states, probe) for _ in range(2)]
    assert torch.equal(runs[0][0], runs[1][0]) and torch.equal(runs[0][1], runs[1][1])


@gpu_test_main(exact_world_size=1, prefix="inkling2_output_gate", partial_state=False)
def run(ctx) -> dict:
    torch.set_float32_matmul_precision("highest")
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "matches_upstream", check_matches_upstream)
    record_check(checks, "backward_repeatable", check_backward_repeatable)
    return {"checks": checks}


if __name__ == "__main__":
    run()
