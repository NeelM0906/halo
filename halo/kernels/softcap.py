"""A softcap ``tanh(x / cap) * cap`` as one Triton kernel each way, in fp32 and rounded to the input's dtype, where an
eager chain makes three passes each way. The backward reads the input, not the output: Liger's cross-entropy writes
its gradient into the softcapped logits it is handed."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

_BLOCK = 2048


@triton.jit(do_not_specialize=["numel", "cap"])
def _forward_kernel(X, OUT, numel, cap, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = offsets < numel
    x = tl.load(X + offsets, mask=ok, other=0.0).to(tl.float32)
    tl.store(OUT + offsets, (tanh(x / cap) * cap).to(OUT.dtype.element_ty), mask=ok)


@triton.jit(do_not_specialize=["numel", "cap"])
def _backward_kernel(X, GRAD, DX, numel, cap, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = offsets < numel
    t = tanh(tl.load(X + offsets, mask=ok, other=0.0).to(tl.float32) / cap)
    grad = tl.load(GRAD + offsets, mask=ok, other=0.0).to(tl.float32)
    tl.store(DX + offsets, (grad * (1.0 - t * t)).to(DX.dtype.element_ty), mask=ok)


def _grid(numel: int) -> tuple[int]:
    return (triton.cdiv(numel, _BLOCK),)


class _Softcap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cap: float) -> torch.Tensor:
        if not x.is_cuda:
            raise ValueError(f"softcap takes a CUDA tensor, got one on {x.device}")
        x = x.contiguous()
        out = torch.empty_like(x)
        _forward_kernel[_grid(x.numel())](x, out, x.numel(), float(cap), BLOCK=_BLOCK)
        ctx.save_for_backward(x)
        ctx.cap = float(cap)
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (x,) = ctx.saved_tensors
        grad = grad.contiguous()
        dx = torch.empty_like(x)
        _backward_kernel[_grid(x.numel())](x, grad, dx, x.numel(), ctx.cap, BLOCK=_BLOCK)
        return dx, None


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    """``torch.tanh(x / cap) * cap`` over a CUDA tensor of any shape, computed in fp32."""
    return _Softcap.apply(x, cap)


def warm_softcap_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile the forward and backward kernels for one dtype."""
    x = torch.zeros(_BLOCK + 1, device=device, dtype=dtype, requires_grad=True)
    softcap(x, 30.0).sum().backward()
