"""A sigmoid gate as one Triton kernel each way: ``values * sigmoid(logits)`` in fp32, rounded to the values' dtype,
the backward rounding each gradient where an eager fp32 chain of the same ops rounds it. It keeps the two inputs, not
the fp32 sigmoid and the fp32 values eager autograd holds, and runs elementwise over any shape."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK = 2048


@triton.jit(do_not_specialize=["numel"])
def _forward_kernel(VALUES, LOGITS, OUT, numel, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = offsets < numel
    values = tl.load(VALUES + offsets, mask=ok, other=0.0).to(tl.float32)
    gate = tl.sigmoid(tl.load(LOGITS + offsets, mask=ok, other=0.0).to(tl.float32))
    tl.store(OUT + offsets, (values * gate).to(OUT.dtype.element_ty), mask=ok)


@triton.jit(do_not_specialize=["numel"])
def _backward_kernel(VALUES, LOGITS, GRAD, DVALUES, DLOGITS, numel, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = offsets < numel
    values = tl.load(VALUES + offsets, mask=ok, other=0.0).to(tl.float32)
    gate = tl.sigmoid(tl.load(LOGITS + offsets, mask=ok, other=0.0).to(tl.float32))
    grad = tl.load(GRAD + offsets, mask=ok, other=0.0).to(tl.float32)
    tl.store(DVALUES + offsets, (grad * gate).to(DVALUES.dtype.element_ty), mask=ok)
    tl.store(DLOGITS + offsets, (grad * values * (1.0 - gate) * gate).to(DLOGITS.dtype.element_ty), mask=ok)


def _grid(numel: int) -> tuple[int]:
    return (triton.cdiv(numel, _BLOCK),)


class _SigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, logits):
        if values.shape != logits.shape or not values.is_cuda:
            raise ValueError(
                f"sigmoid_gate takes CUDA values and logits of one shape, got {tuple(values.shape)} on "
                f"{values.device} and {tuple(logits.shape)}"
            )
        values, logits = values.contiguous(), logits.contiguous()
        out = torch.empty_like(values)
        _forward_kernel[_grid(values.numel())](values, logits, out, values.numel(), BLOCK=_BLOCK)
        ctx.save_for_backward(values, logits)
        return out

    @staticmethod
    def backward(ctx, grad):
        values, logits = ctx.saved_tensors
        grad = grad.contiguous()
        dvalues, dlogits = torch.empty_like(values), torch.empty_like(logits)
        _backward_kernel[_grid(values.numel())](values, logits, grad, dvalues, dlogits, values.numel(), BLOCK=_BLOCK)
        return dvalues, dlogits


def sigmoid_gate(values: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """``(values.float() * sigmoid(logits.float())).to(values.dtype)``, both inputs on CUDA and of one shape."""
    return _SigmoidGate.apply(values, logits)


def warm_sigmoid_gate_kernels(device: torch.device, values_dtype: torch.dtype, logits_dtype: torch.dtype) -> None:
    """Compile the forward and backward kernels for one pair of dtypes."""
    values = torch.zeros(_BLOCK + 1, device=device, dtype=values_dtype, requires_grad=True)
    logits = torch.zeros(_BLOCK + 1, device=device, dtype=logits_dtype, requires_grad=True)
    sigmoid_gate(values, logits).sum().backward()
