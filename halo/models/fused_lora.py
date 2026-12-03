"""PEFT's ``lora.Linear`` forward on CUDA with one active plain adapter: the base layer stays a module call and the
adapter's contribution runs as :func:`halo.kernels.lora_linear.lora_linear_add`. Any other layer or call runs PEFT's
own forward."""

import torch
import torch.nn as nn
from peft.tuners.lora.layer import Linear

from halo.kernels.lora_linear import (
    ACTIVATION_DTYPES,
    MAX_FUSED_RANK,
    fused_lora_enabled,
    lora_linear_add,
    lora_modes,
    warm_lora_linear_kernels,
)
from halo.models.gradient_checkpointing import patch_layer_forward

_UPSTREAM_LORA_LINEAR_FORWARD = Linear.forward


def _plain_factor(module: nn.Module) -> bool:
    return (
        type(module) is nn.Linear
        and module.bias is None
        # A plain parameter: no DTensor or other subclass, whose storage the kernel cannot read.
        and type(module.weight) is nn.Parameter
    )


def _lowp_mode(x: torch.Tensor, factor_dtype: torch.dtype) -> bool | None:
    """Whether PEFT's chain runs this call's matmuls in ``x``'s dtype (``True``) or in fp32 (``False``), or ``None``
    where the kernel matches neither: under autocast only to ``x``'s own dtype, outside it fp32 factors only at the
    ``highest`` fp32 matmul precision the kernel computes at."""
    device = x.device.type
    if torch.is_autocast_enabled(device):
        return True if torch.get_autocast_dtype(device) == x.dtype else None
    if factor_dtype == torch.float32:
        return False if torch.get_float32_matmul_precision() == "highest" else None
    return True


def _fused_call(layer: Linear, x: torch.Tensor) -> tuple[str, bool] | None:
    """The adapter the kernel computes for this call and its ``lowp`` mode, or ``None`` where PEFT's forward must
    run: anything but one active plain adapter with no dropout and rank at most :data:`MAX_FUSED_RANK`, its factors
    in one of the :func:`lora_modes` of the bf16, fp16 or fp32 dtype ``x`` feeds its ``nn.Linear`` in."""
    if type(layer) is not Linear or layer.disable_adapters or layer.merged or not x.is_cuda:
        return None
    adapters = layer.active_adapters
    if len(adapters) != 1 or adapters[0] not in layer.lora_A or adapters[0] in layer.lora_variant:
        return None
    adapter = adapters[0]
    lora_a, lora_b, base = layer.lora_A[adapter], layer.lora_B[adapter], layer.base_layer
    if not (
        layer.cast_input_dtype_enabled
        and type(layer.lora_dropout[adapter]) is nn.Identity
        and _plain_factor(lora_a)
        and _plain_factor(lora_b)
        and lora_b.weight.dtype == lora_a.weight.dtype
        and layer.r[adapter] <= MAX_FUSED_RANK
        and type(base) is nn.Linear
        and x.dtype in ACTIVATION_DTYPES
        and base.weight.dtype == x.dtype
    ):
        return None
    lowp = _lowp_mode(x, lora_a.weight.dtype)
    if lowp is None or lowp not in lora_modes(x.dtype, lora_a.weight.dtype):
        return None
    return adapter, lowp


def _fused_lora_linear_forward(self: Linear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    call = None if args or kwargs else _fused_call(self, x)
    if call is None:
        return _UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    adapter, lowp = call
    return lora_linear_add(
        self.base_layer(x),
        x,
        self.lora_A[adapter].weight,
        self.lora_B[adapter].weight,
        self.scaling[adapter],
        lowp=lowp,
    )


def patch_peft_lora_linear_forward() -> None:
    """Route ``peft.tuners.lora.layer.Linear.forward`` through :func:`_fused_lora_linear_forward` unless
    ``HALO_FUSED_LORA=0``. Idempotent."""
    if fused_lora_enabled():
        patch_layer_forward(Linear, _fused_lora_linear_forward)


def warm_fused_lora_kernels(model: nn.Module) -> None:
    """Compile the fused kernel for every adapter geometry of ``model``'s LoRA linears the fused path can take.
    Rank-local; a no-op without CUDA or under ``HALO_FUSED_LORA=0``."""
    if not (fused_lora_enabled() and torch.cuda.is_available()):
        return
    geometries = {
        (layer.base_layer.weight.dtype, layer.in_features, layer.out_features, layer.r[adapter])
        for layer in model.modules()
        if type(layer) is Linear and type(layer.base_layer) is nn.Linear
        for adapter in layer.lora_A
        if layer.r[adapter] <= MAX_FUSED_RANK
    }
    device = torch.device("cuda", torch.cuda.current_device())
    for dtype, in_features, out_features, rank in sorted(geometries, key=str):
        if dtype in ACTIVATION_DTYPES:
            warm_lora_linear_kernels(device, dtype, in_features, out_features, rank)
