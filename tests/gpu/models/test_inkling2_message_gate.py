#!/usr/bin/env python
"""Inkling-2-Mini's message gate on the fused kernels at Mini's width (2304, rank 64), 8,192 tokens: against
upstream's forward with its fp32 projections, and against the eager composition with bf16 projections, the run
dtype's cast, in outputs and in the gradients of the states, the message and every projection."""

from types import SimpleNamespace

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.kernels.message_gate import message_gate_inputs_eager, message_gate_mix_eager
from halo.models.families.inkling2 import UPSTREAM_MESSAGE_GATE_FORWARD, _message_gate_forward
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
HIDDEN, RANK, TOKENS = 2304, 64, 8192


def _eager_forward(gate, hidden_states, message):
    """The fused forward's composition with the eager norms and mix."""
    gate_inputs = message_gate_inputs_eager(hidden_states, message, gate.norm.eps, gate.down_proj.weight.dtype)
    gate_hidden_states = gate.down_proj(gate_inputs)
    forget = gate.forget_gate_proj(gate_hidden_states.to(gate.forget_gate_proj.weight.dtype))
    gain = gate.message_gate_proj(gate_hidden_states.to(gate.message_gate_proj.weight.dtype))
    return message_gate_mix_eager(hidden_states, message, forget, gain)


def _scored(forward, gate, hidden_states, message, probe):
    hidden_states.grad = message.grad = None
    gate.zero_grad(set_to_none=True)
    out = forward(gate, hidden_states, message)
    (out * probe).sum().backward()
    grads = {name: param.grad.float() for name, param in gate.named_parameters()}
    return out.detach(), hidden_states.grad.clone(), message.grad.clone(), grads


def _assert_close_to_scale(got: torch.Tensor, want: torch.Tensor, atol: float) -> None:
    scale = want.abs().max()
    torch.testing.assert_close(got / scale, want / scale, rtol=0, atol=atol)


def check_matches(reference, dtype: torch.dtype, atol: float) -> None:
    config = SimpleNamespace(rms_norm_eps=1e-6, hidden_size=HIDDEN, loop_gate_rank=RANK)
    gate = loop_modeling.Inkling2LoopMessageGate(config).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(0)
    for param in gate.parameters():
        torch.nn.init.normal_(param, std=param.shape[-1] ** -0.5, generator=generator)
    gate.down_proj.to(dtype)
    if dtype != torch.float32:
        gate.forget_gate_proj.to(dtype)
        gate.message_gate_proj.to(dtype)
    # A looped layer gates its fp32 residual read against one of four fp32 messages a position.
    hidden_states = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator).requires_grad_()
    messages = torch.randn(1, TOKENS, 4, HIDDEN, device=DEV, generator=generator)
    message = messages[..., 1, :].detach().requires_grad_()
    probe = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator)
    want = _scored(reference, gate, hidden_states, message, probe)
    got = _scored(_message_gate_forward, gate, hidden_states, message, probe)
    torch.testing.assert_close(got[0], want[0], rtol=atol, atol=atol)
    _assert_close_to_scale(got[1], want[1], atol)
    _assert_close_to_scale(got[2], want[2], atol)
    for name, grad in want[3].items():
        _assert_close_to_scale(got[3][name], grad, 10 * atol)


@gpu_test_main(exact_world_size=1, prefix="inkling2_message_gate", partial_state=False)
def run(ctx) -> dict:
    torch.set_float32_matmul_precision("highest")
    checks: dict[str, bool] = {}
    record_check(checks, "upstream_fp32", lambda: check_matches(UPSTREAM_MESSAGE_GATE_FORWARD, torch.float32, 1e-5))
    # bf16 rounding of the down projection's input moves by one ulp where the two norms' fp32 sums differ.
    record_check(checks, "eager_bf16", lambda: check_matches(_eager_forward, torch.bfloat16, 2e-2))
    return {"checks": checks}


if __name__ == "__main__":
    run()
