"""An output-head ``Linear`` whose width is off a multiple of 8, run as one GEMM over its rows up to the last multiple of 8
and one over the few left: cuBLAS takes a 2-element-aligned kernel for the whole head otherwise, 2.4x slower at
Inkling-2-Mini's 200,058-wide head on H200. The logits land in rows padded to that multiple; a view is returned."""

from __future__ import annotations

import torch
from torch import nn
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from halo.env import env_flag

_GEMM_ALIGNMENT = 8
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


def uses_aligned_head() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_ALIGNED_HEAD", True)


def _padded_rows(like: torch.Tensor, rows: int, width: int) -> torch.Tensor:
    """``[rows, width]`` whose rows sit a multiple of the GEMM alignment apart."""
    stride = -(-width // _GEMM_ALIGNMENT) * _GEMM_ALIGNMENT
    return like.new_empty(rows, stride)[:, :width]


class _AlignedHeadLinear(Function):
    """``hidden @ weight.T`` with the weight's rows split at the last multiple of 8, both ways."""

    @staticmethod
    def forward(ctx, hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        width = weight.shape[0]
        aligned = width // _GEMM_ALIGNMENT * _GEMM_ALIGNMENT
        flat = hidden.reshape(-1, hidden.shape[-1])
        logits = _padded_rows(flat, flat.shape[0], width)
        torch.mm(flat, weight[:aligned].t(), out=logits[:, :aligned])
        torch.mm(flat, weight[aligned:].t(), out=logits[:, aligned:])
        ctx.save_for_backward(flat if ctx.needs_input_grad[1] else None, weight)
        ctx.hidden_shape = hidden.shape
        return logits.view(*hidden.shape[:-1], width)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_logits: torch.Tensor):
        flat, weight = ctx.saved_tensors
        width = weight.shape[0]
        aligned = width // _GEMM_ALIGNMENT * _GEMM_ALIGNMENT
        grad = _padded_rows(grad_logits, grad_logits.numel() // width, width)
        grad.copy_(grad_logits.reshape(-1, width))
        grad_hidden = grad_weight = None
        if ctx.needs_input_grad[0]:
            remainder = torch.mm(grad[:, aligned:], weight[aligned:])
            grad_hidden = torch.addmm(remainder, grad[:, :aligned], weight[:aligned]).view(ctx.hidden_shape)
        if ctx.needs_input_grad[1]:
            grad_weight = torch.empty_like(weight)
            torch.mm(grad[:, :aligned].t(), flat, out=grad_weight[:aligned])
            torch.mm(grad[:, aligned:].t(), flat, out=grad_weight[aligned:])
        return grad_hidden, grad_weight


class AlignedHeadLinear(nn.Linear):
    """A bias-free head ``Linear`` whose CUDA calls take :class:`_AlignedHeadLinear`. A sharded (DTensor) weight, an
    autocast to another dtype, or the knob off runs ``nn.Linear``'s forward."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if (
            input.is_cuda
            and input.dtype == weight.dtype
            and weight.dtype in _SUPPORTED_DTYPES
            and type(weight) in (torch.Tensor, nn.Parameter)
            and weight.is_contiguous()
            and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == input.dtype)
            and uses_aligned_head()
        ):
            return _AlignedHeadLinear.apply(input, weight)
        return super().forward(input)


def apply_aligned_output_head(model: nn.Module) -> bool:
    """Give the model's output head :class:`AlignedHeadLinear`'s forward where it is a plain bias-free ``nn.Linear``
    holding an unsharded weight off a multiple of 8 rows; returns whether it did. Idempotent."""
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if (
        type(head) is not nn.Linear
        or head.bias is not None
        or type(head.weight) is not nn.Parameter
        or head.out_features % _GEMM_ALIGNMENT == 0
        or head.out_features < _GEMM_ALIGNMENT
    ):
        return False
    head.__class__ = AlignedHeadLinear
    return True
