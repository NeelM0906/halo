"""Checks of Inkling 2's fused kernels (``halo/kernels/attention_residual.py``, ``halo/kernels/message_gate.py``) under
``TRITON_INTERPRET=1``: each kernel pair against its eager form, and every layout's launch against the binaries the
warm-up compiles. Each returns its findings, empty when the check holds."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels import attention_residual as residual_kernels
from halo.kernels import message_gate as gate_kernels
from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys


@triton.jit
def _interpreted_tanh(x):
    """The interpreter has no libdevice ``tanh``; this one is exact to fp32 rounding away from zero."""
    t = tl.exp(-2.0 * tl.abs(x))
    return tl.where(x < 0, -1.0, 1.0) * (1.0 - t) / (1.0 + t)


# The kernels read ``tanh`` from their module's globals when interpreted.
gate_kernels.tanh = _interpreted_tanh

# Off every column tile, so each pass masks a tail.
_HIDDEN = 40
# A multiple of 16, as the released widths are: the launch-key check's width.
_KEY_HIDDEN = 64
_MAX_BLOCKS = 9
_EPS = 1e-6


def _mismatches(label: str, got, want, tol: float = 1e-5) -> list[str]:
    return [
        f"{label} {name}: max |diff| {(g - w).abs().max().item():.3g}"
        for name, g, w in zip(("output", *(f"grad {i}" for i in range(len(got) - 1))), got, want, strict=True)
        if not torch.allclose(g, w, rtol=tol, atol=tol)
    ]


def _scored(forward, inputs: tuple[torch.Tensor, ...], probe: torch.Tensor) -> list[torch.Tensor]:
    out = forward(*inputs)
    return [out.detach(), *torch.autograd.grad((out * probe).sum(), inputs)]


def _residual_inputs(blocks, num_queries, *, tokens=(2, 3), hidden=_HIDDEN, sliced=False, generator=None):
    """Block states, the partial block and queries; ``sliced`` reads the blocks as a view past a stack's first row."""
    stack = torch.randn(*tokens, blocks + 1, hidden, generator=generator)
    block_states = stack[..., 1:, :] if sliced else stack[..., :blocks, :].contiguous()
    partial = torch.randn(*tokens, hidden, generator=generator)
    queries = torch.randn(num_queries, hidden, generator=generator)
    return tuple(x.requires_grad_() for x in (block_states, partial, queries))


def attention_residual_mismatches() -> list[str]:
    generator = torch.Generator().manual_seed(0)
    findings = []
    for blocks in (0, 1, 3, _MAX_BLOCKS):
        for num_queries in (1, 3, 4):
            for sliced in (False, True):
                inputs = _residual_inputs(blocks, num_queries, sliced=sliced, generator=generator)
                probe = torch.randn(2, 3, num_queries, _HIDDEN, generator=generator)
                want = _scored(lambda *x: residual_kernels.attention_residual_eager(*x, _EPS), inputs, probe)
                got = _scored(lambda *x: residual_kernels._AttentionResidual.apply(*x, _EPS), inputs, probe)
                findings += _mismatches(f"blocks={blocks} queries={num_queries} sliced={sliced}", got, want)
    return findings


def _gate_inputs(*, tokens=(2, 3), hidden=_HIDDEN, generator=None):
    """A full layer's residual read (one of three a position) and one of four messages, both strided views."""
    hidden_states = torch.randn(*tokens, 3, hidden, generator=generator)[..., 0, :]
    message = torch.randn(*tokens, 4, hidden, generator=generator)[..., 2, :]
    return hidden_states.requires_grad_(), message.requires_grad_()


def message_gate_mismatches() -> list[str]:
    generator = torch.Generator().manual_seed(1)
    hidden_states, message = _gate_inputs(generator=generator)
    probe = torch.randn(2, 3, 2 * _HIDDEN, generator=generator)
    inputs = (hidden_states, message)
    want = _scored(lambda *x: gate_kernels.message_gate_inputs_eager(*x, _EPS, torch.float32), inputs, probe)
    got = _scored(lambda *x: gate_kernels._GateInputs.apply(*x, _EPS, torch.float32), inputs, probe)
    findings = _mismatches("gate inputs", got, want)
    forget, gain = (torch.randn(2, 3, _HIDDEN, generator=generator).requires_grad_() for _ in range(2))
    probe = torch.randn(2, 3, _HIDDEN, generator=generator)
    inputs = (hidden_states, message, forget, gain)
    want = _scored(gate_kernels.message_gate_mix_eager, inputs, probe)
    got = _scored(gate_kernels._GateMix.apply, inputs, probe)
    return findings + _mismatches("gate mix", got, want)


def _kernels() -> list:
    return [
        residual_kernels._residual_fwd_kernel,
        residual_kernels._residual_bwd_kernel,
        gate_kernels._inputs_fwd_kernel,
        gate_kernels._inputs_bwd_kernel,
        gate_kernels._mix_fwd_kernel,
        gate_kernels._mix_bwd_kernel,
    ]


def _run_layouts() -> None:
    """Every block count a 48-layer stack reaches, each query count, at several position counts, contiguous and read
    in place; the gate at the same positions."""
    for tokens in (1, 33):
        for blocks in range(_MAX_BLOCKS + 1):
            for num_queries in (1, 3, 4):
                for sliced in (False, True):
                    inputs = _residual_inputs(blocks, num_queries, tokens=(tokens,), hidden=_KEY_HIDDEN, sliced=sliced)
                    out = residual_kernels._AttentionResidual.apply(*inputs, _EPS)
                    torch.autograd.grad(out.sum(), inputs)
        hidden_states, message = _gate_inputs(tokens=(tokens,), hidden=_KEY_HIDDEN)
        out = gate_kernels._GateInputs.apply(hidden_states, message, _EPS, torch.float32)
        torch.autograd.grad(out.sum(), (hidden_states, message))
        gates = [torch.randn(tokens, _KEY_HIDDEN).requires_grad_() for _ in range(2)]
        out = gate_kernels._GateMix.apply(hidden_states, message, *gates)
        torch.autograd.grad(out.sum(), (hidden_states, message, *gates))


def launch_key_findings() -> list[str]:
    """Each launch whose specialization no warm-up launch of its kernel shares, with the arguments that moved."""
    kernels = _kernels()
    with recorded_launch_keys(kernels) as warm_launches:
        for num_queries in (1, 3, 4):
            residual_kernels.warm_attention_residual_kernels(
                torch.device("cpu"),
                torch.float32,
                (torch.float32,),
                torch.float32,
                _KEY_HIDDEN,
                num_queries,
                _MAX_BLOCKS,
            )
        gate_kernels.warm_message_gate_kernels(torch.device("cpu"), torch.float32, torch.float32, _KEY_HIDDEN, _EPS)
    warmed: dict[str, list[tuple]] = {}
    for name, _names, key in warm_launches:
        warmed.setdefault(name, []).append(key)
    with recorded_launch_keys(kernels) as launches:
        _run_layouts()
    findings = set()
    for name, names, key in launches:
        if key not in warmed.get(name, []):
            moved = min((moved_arguments(names, key, ref) for ref in warmed.get(name, [])), key=len, default=names)
            findings.add(f"{name} ({', '.join(moved)})")
    return sorted(findings)
