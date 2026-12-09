"""PEFT's LoRA ``Linear`` forward with each adapter's ``result + lora_B(h) * scaling`` as one in-place cuBLAS
``addmm`` on the base output, behind ``HALO_LORA_ADDMM``: two elementwise passes over the output and two launches fewer
each way. The backward scales inside its two GEMMs, which a power-of-two scaling leaves bit for bit. PEFT's forward is
the reference and the fallback, so the knob off, or a layer or call the fast path does not serve, runs it."""

from __future__ import annotations

import functools

import torch
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_FORWARD_ATTR = "_halo_lora_addmm"
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def uses_lora_addmm() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_LORA_ADDMM", True)


class _ScaledAddmm(torch.autograd.Function):
    """``result + scaling * h @ weight.T`` over the last dim, written into ``result`` when it is dense."""

    @staticmethod
    def forward(ctx, result, h, weight, scaling):
        out_features, rank = weight.shape
        rows = h.reshape(-1, rank)
        if result.is_contiguous():
            result.view(-1, out_features).addmm_(rows, weight.t(), alpha=scaling)
            ctx.mark_dirty(result)
            out = result
        else:
            out = torch.addmm(result.reshape(-1, out_features), rows, weight.t(), alpha=scaling).view(result.shape)
        ctx.save_for_backward(h, weight)
        ctx.scaling = scaling
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        h, weight = ctx.saved_tensors
        grad = grad_out.reshape(-1, weight.shape[0])
        # beta=0 ignores the first operand, so an uninitialized scalar stands in and no fill is launched.
        unused = grad.new_empty(())
        grad_h = grad_weight = None
        if ctx.needs_input_grad[1]:
            grad_h = torch.addmm(unused, grad, weight, beta=0, alpha=ctx.scaling).view(h.shape)
        if ctx.needs_input_grad[2]:
            grad_weight = torch.addmm(unused, grad.t(), h.reshape(-1, weight.shape[1]), beta=0, alpha=ctx.scaling)
        return grad_out, grad_h, grad_weight, None


def _is_plain(t: torch.Tensor) -> bool:
    # A DTensor is a subclass of Tensor: a sharded weight cuBLAS cannot read whole.
    return type(t) in (torch.Tensor, nn.Parameter)


def _serves(layer: LoraLinear, x: torch.Tensor) -> bool:
    """Plain LoRA on a dense ``nn.Linear`` base, unmerged and enabled, every active adapter bias-free and in ``x``'s
    CUDA dtype under no other autocast dtype, with plain weights."""
    if not (uses_lora_addmm() and x.is_cuda and x.dtype in _SUPPORTED_DTYPES and _is_plain(x)):
        return False
    if layer.disable_adapters or layer.merged or type(layer.base_layer) is not nn.Linear:
        return False
    if torch.is_autocast_enabled("cuda") and x.dtype != torch.get_autocast_dtype("cuda"):
        return False
    if layer.base_layer.weight.dtype != x.dtype or not _is_plain(layer.base_layer.weight):
        return False
    for name in layer.active_adapters:
        if name not in layer.lora_A or name in layer.lora_variant:
            return False
        lora_a, lora_b = layer.lora_A[name], layer.lora_B[name]
        if type(lora_a) is not nn.Linear or type(lora_b) is not nn.Linear or lora_b.bias is not None:
            return False
        if lora_a.weight.dtype != x.dtype or lora_b.weight.dtype != x.dtype or not _is_plain(lora_b.weight):
            return False
    return True


def _lora_linear_forward(original):
    @functools.wraps(original)
    def forward(self, x, *args, **kwargs):
        if args or kwargs or not _serves(self, x):
            return original(self, x, *args, **kwargs)
        result = self.base_layer(x)
        for name in self.active_adapters:
            h = self.lora_A[name](self.lora_dropout[name](x))
            result = _ScaledAddmm.apply(result, h, self.lora_B[name].weight, self.scaling[name])
        return result

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def patch_lora_linear_forward() -> None:
    """Idempotent. Replace PEFT's LoRA ``Linear.forward`` with the fast path that falls back to it; a moved upstream
    signature raises."""
    if getattr(LoraLinear.forward, _FORWARD_ATTR, False):
        return
    verify_upstream_parameters(LoraLinear.forward, ("self", "x", "args", "kwargs"), "patch_lora_linear_forward")
    patch_layer_forward(LoraLinear, _lora_linear_forward(LoraLinear.forward))
