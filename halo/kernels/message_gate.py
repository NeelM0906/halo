"""Inkling-2-Mini's message gate around its three projections: the RMS-normalized pair ``[norm(hidden), norm(message)]``
at the down projection's dtype, and the mix ``(1 - tanh(forget)) * hidden + tanh(gate) * message`` in fp32. On CUDA
each is one Triton program per position, forward and backward, so a gate launches two kernels beside its GEMMs."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.kernels.attention_residual import token_rows

_BLOCK_H = 1024


@triton.jit
def _sum_of_squares(base, hidden, BLOCK_H: tl.constexpr):
    squares = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        x = tl.load(base + cols, mask=cols < hidden, other=0.0).to(tl.float32)
        squares += x * x
    return tl.sum(squares, axis=0)


# Strides are in rows of ``hidden``: a message is one of four per position, a full layer's state one of three.
@triton.jit(do_not_specialize=["hidden_rows", "message_rows"])
def _inputs_fwd_kernel(
    hidden_ptr, message_ptr, out_ptr, rstd_ptr, hidden, hidden_rows, message_rows, eps, BLOCK_H: tl.constexpr
):
    token = tl.program_id(0).to(tl.int64)
    hidden_base = hidden_ptr + token * hidden_rows * hidden
    message_base = message_ptr + token * message_rows * hidden
    hidden_rstd = tl.rsqrt(_sum_of_squares(hidden_base, hidden, BLOCK_H) / hidden + eps)
    message_rstd = tl.rsqrt(_sum_of_squares(message_base, hidden, BLOCK_H) / hidden + eps)
    tl.store(rstd_ptr + 2 * token, hidden_rstd)
    tl.store(rstd_ptr + 2 * token + 1, message_rstd)
    out_base = out_ptr + token * 2 * hidden
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        x = tl.load(hidden_base + cols, mask=in_col, other=0.0).to(tl.float32)
        m = tl.load(message_base + cols, mask=in_col, other=0.0).to(tl.float32)
        tl.store(out_base + cols, (x * hidden_rstd).to(out_ptr.dtype.element_ty), mask=in_col)
        tl.store(out_base + hidden + cols, (m * message_rstd).to(out_ptr.dtype.element_ty), mask=in_col)


@triton.jit
def _norm_backward(x_base, grad_base, dx_base, rstd, hidden, BLOCK_H: tl.constexpr):
    # y = r * x with r = rsqrt(mean(x^2) + eps): dx = r * dy - x * r^3 * (dy . x) / hidden.
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        x = tl.load(x_base + cols, mask=in_col, other=0.0).to(tl.float32)
        dot += tl.load(grad_base + cols, mask=in_col, other=0.0).to(tl.float32) * x
    coefficient = rstd * rstd * rstd * tl.sum(dot, axis=0) / hidden
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        x = tl.load(x_base + cols, mask=in_col, other=0.0).to(tl.float32)
        grad = tl.load(grad_base + cols, mask=in_col, other=0.0).to(tl.float32)
        tl.store(dx_base + cols, (rstd * grad - x * coefficient).to(dx_base.dtype.element_ty), mask=in_col)


@triton.jit(do_not_specialize=["hidden_rows", "message_rows"])
def _inputs_bwd_kernel(
    hidden_ptr,
    message_ptr,
    rstd_ptr,
    grad_ptr,
    dhidden_ptr,
    dmessage_ptr,
    hidden,
    hidden_rows,
    message_rows,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    grad_base = grad_ptr + token * 2 * hidden
    hidden_base = hidden_ptr + token * hidden_rows * hidden
    message_base = message_ptr + token * message_rows * hidden
    hidden_rstd = tl.load(rstd_ptr + 2 * token)
    message_rstd = tl.load(rstd_ptr + 2 * token + 1)
    _norm_backward(hidden_base, grad_base, dhidden_ptr + token * hidden, hidden_rstd, hidden, BLOCK_H)
    _norm_backward(message_base, grad_base + hidden, dmessage_ptr + token * hidden, message_rstd, hidden, BLOCK_H)


@triton.jit(do_not_specialize=["hidden_rows", "message_rows"])
def _mix_fwd_kernel(
    hidden_ptr, message_ptr, forget_ptr, gate_ptr, out_ptr, hidden, hidden_rows, message_rows, BLOCK_H: tl.constexpr
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    in_col = cols < hidden
    x = tl.load(hidden_ptr + token * hidden_rows * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
    m = tl.load(message_ptr + token * message_rows * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
    forget = tanh(tl.load(forget_ptr + token * hidden + cols, mask=in_col, other=0.0).to(tl.float32))
    gate = tanh(tl.load(gate_ptr + token * hidden + cols, mask=in_col, other=0.0).to(tl.float32))
    tl.store(out_ptr + token * hidden + cols, (1 - forget) * x + gate * m, mask=in_col)


@triton.jit(do_not_specialize=["hidden_rows", "message_rows"])
def _mix_bwd_kernel(
    hidden_ptr,
    message_ptr,
    forget_ptr,
    gate_ptr,
    grad_ptr,
    dhidden_ptr,
    dmessage_ptr,
    dforget_ptr,
    dgate_ptr,
    hidden,
    hidden_rows,
    message_rows,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    in_col = cols < hidden
    row = token * hidden + cols
    x = tl.load(hidden_ptr + token * hidden_rows * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
    m = tl.load(message_ptr + token * message_rows * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
    forget = tanh(tl.load(forget_ptr + row, mask=in_col, other=0.0).to(tl.float32))
    gate = tanh(tl.load(gate_ptr + row, mask=in_col, other=0.0).to(tl.float32))
    grad = tl.load(grad_ptr + row, mask=in_col, other=0.0)
    tl.store(dhidden_ptr + row, ((1 - forget) * grad).to(dhidden_ptr.dtype.element_ty), mask=in_col)
    tl.store(dmessage_ptr + row, (gate * grad).to(dmessage_ptr.dtype.element_ty), mask=in_col)
    tl.store(dforget_ptr + row, (-grad * x * (1 - forget * forget)).to(dforget_ptr.dtype.element_ty), mask=in_col)
    tl.store(dgate_ptr + row, (grad * m * (1 - gate * gate)).to(dgate_ptr.dtype.element_ty), mask=in_col)


def _pair_rows(hidden_states: torch.Tensor, message: torch.Tensor) -> tuple[torch.Tensor, int, torch.Tensor, int]:
    if hidden_states.shape != message.shape:
        raise ValueError(
            f"hidden states of shape {tuple(hidden_states.shape)} and a message of shape {tuple(message.shape)} do "
            "not gate together: the message gate needs one message per hidden state."
        )
    hidden = hidden_states.shape[-1]
    hidden_rows, hidden_stride = token_rows(hidden_states, 1, hidden)
    message_rows, message_stride = token_rows(message, 1, hidden)
    return hidden_rows, hidden_stride, message_rows, message_stride


class _GateInputs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, message, eps, dtype):
        hidden_rows, hidden_stride, message_rows, message_stride = _pair_rows(hidden_states, message)
        tokens, hidden = hidden_rows.shape[0], hidden_states.shape[-1]
        out = torch.empty(tokens, 2 * hidden, device=hidden_states.device, dtype=dtype)
        rstd = torch.empty(tokens, 2, device=hidden_states.device, dtype=torch.float32)
        if tokens:
            _inputs_fwd_kernel[(tokens,)](
                hidden_rows, message_rows, out, rstd, hidden, hidden_stride, message_stride, eps, BLOCK_H=_BLOCK_H
            )
        ctx.save_for_backward(hidden_rows, message_rows, rstd)
        ctx.layout = (hidden_states.shape, hidden_stride, message_stride)
        return out.view(*hidden_states.shape[:-1], 2 * hidden)

    @staticmethod
    def backward(ctx, grad_out):
        hidden_rows, message_rows, rstd = ctx.saved_tensors
        shape, hidden_stride, message_stride = ctx.layout
        tokens, hidden = hidden_rows.shape[0], shape[-1]
        grad = grad_out.contiguous()
        dhidden = torch.empty(tokens, hidden, device=grad.device, dtype=hidden_rows.dtype)
        dmessage = torch.empty(tokens, hidden, device=grad.device, dtype=message_rows.dtype)
        if tokens:
            _inputs_bwd_kernel[(tokens,)](
                hidden_rows,
                message_rows,
                rstd,
                grad,
                dhidden,
                dmessage,
                hidden,
                hidden_stride,
                message_stride,
                BLOCK_H=_BLOCK_H,
            )
        return dhidden.view(shape), dmessage.view(shape), None, None


class _GateMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, message, forget, gate):
        hidden_rows, hidden_stride, message_rows, message_stride = _pair_rows(hidden_states, message)
        tokens, hidden = hidden_rows.shape[0], hidden_states.shape[-1]
        forget, gate = forget.reshape(tokens, hidden).contiguous(), gate.reshape(tokens, hidden).contiguous()
        out = torch.empty(tokens, hidden, device=hidden_states.device, dtype=torch.float32)
        grid = (tokens, triton.cdiv(hidden, _BLOCK_H))
        if tokens:
            _mix_fwd_kernel[grid](
                hidden_rows, message_rows, forget, gate, out, hidden, hidden_stride, message_stride, BLOCK_H=_BLOCK_H
            )
        ctx.save_for_backward(hidden_rows, message_rows, forget, gate)
        ctx.layout = (hidden_states.shape, hidden_stride, message_stride)
        return out.view(hidden_states.shape)

    @staticmethod
    def backward(ctx, grad_out):
        hidden_rows, message_rows, forget, gate = ctx.saved_tensors
        shape, hidden_stride, message_stride = ctx.layout
        tokens, hidden = forget.shape
        grad = grad_out.float().contiguous()
        dhidden = torch.empty(tokens, hidden, device=grad.device, dtype=hidden_rows.dtype)
        dmessage = torch.empty(tokens, hidden, device=grad.device, dtype=message_rows.dtype)
        dforget, dgate = torch.empty_like(forget), torch.empty_like(gate)
        if tokens:
            _mix_bwd_kernel[(tokens, triton.cdiv(hidden, _BLOCK_H))](
                hidden_rows,
                message_rows,
                forget,
                gate,
                grad,
                dhidden,
                dmessage,
                dforget,
                dgate,
                hidden,
                hidden_stride,
                message_stride,
                BLOCK_H=_BLOCK_H,
            )
        return dhidden.view(shape), dmessage.view(shape), dforget.view(shape), dgate.view(shape)


def message_gate_inputs_eager(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype
) -> torch.Tensor:
    normed = [
        x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) for x in (hidden_states.float(), message.float())
    ]
    return torch.cat(normed, dim=-1).to(dtype)


def message_gate_mix_eager(
    hidden_states: torch.Tensor, message: torch.Tensor, forget: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    return (1 - torch.tanh(forget.float())) * hidden_states.float() + torch.tanh(gate.float()) * message.float()


def message_gate_inputs(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype
) -> torch.Tensor:
    """``[..., 2 * hidden]`` at ``dtype``: ``hidden_states`` and ``message``, each RMS-normalized (unweighted, ``eps``)
    in fp32, side by side. Raises on a message of another shape."""
    if hidden_states.is_cuda:
        return _GateInputs.apply(hidden_states, message, eps, dtype)
    return message_gate_inputs_eager(hidden_states, message, eps, dtype)


def message_gate_mix(
    hidden_states: torch.Tensor, message: torch.Tensor, forget: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    """fp32 ``(1 - tanh(forget)) * hidden_states + tanh(gate) * message``, the gate pre-activations read at their own
    dtype. Raises on a message of another shape."""
    if hidden_states.is_cuda:
        return _GateMix.apply(hidden_states, message, forget, gate)
    return message_gate_mix_eager(hidden_states, message, forget, gate)


def warm_message_gate_kernels(
    device: torch.device, input_dtype: torch.dtype, gate_dtype: torch.dtype, hidden: int, eps: float
) -> None:
    """Compile both kernel pairs for one position: fp32 states, the down projection's input at ``input_dtype`` and
    the gate pre-activations at ``gate_dtype``. Rank-local."""
    states = [torch.zeros(1, hidden, device=device, requires_grad=True) for _ in range(2)]
    gates = [torch.zeros(1, hidden, device=device, dtype=gate_dtype, requires_grad=True) for _ in range(2)]
    inputs = _GateInputs.apply(*states, eps, input_dtype)
    torch.autograd.grad(inputs, states, torch.ones_like(inputs))
    out = _GateMix.apply(*states, *gates)
    torch.autograd.grad(out, [*states, *gates], torch.ones_like(out))
