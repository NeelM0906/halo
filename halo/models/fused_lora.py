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
    warm_lora_linear_kernels,
)
from halo.models.gradient_checkpointing import patch_layer_forward

_UPSTREAM_LORA_LINEAR_FORWARD = Linear.forward


def _plain_fp32_factor(module: nn.Module) -> bool:
    return (
        type(module) is nn.Linear
        and module.bias is None
        and module.weight.dtype == torch.float32
        # A plain parameter: no DTensor or other subclass, whose storage the kernel cannot read.
        and type(module.weight) is nn.Parameter
    )


def _fused_adapter(layer: Linear, x: torch.Tensor) -> str | None:
    """The adapter the kernel computes for this call, or ``None`` where PEFT's forward must run: anything but one
    active plain adapter with fp32 factors, no dropout and rank at most :data:`MAX_FUSED_RANK` over an ``nn.Linear``
    fed its own bf16, fp16 or fp32 dtype; under autocast only to that dtype, outside it only at the ``highest`` fp32
    matmul precision the kernel matches."""
    if type(layer) is not Linear or layer.disable_adapters or layer.merged or not x.is_cuda:
        return None
    adapters = layer.active_adapters
    if len(adapters) != 1 or adapters[0] not in layer.lora_A or adapters[0] in layer.lora_variant:
        return None
    adapter = adapters[0]
    base = layer.base_layer
    if not (
        layer.cast_input_dtype_enabled
        and type(layer.lora_dropout[adapter]) is nn.Identity
        and _plain_fp32_factor(layer.lora_A[adapter])
        and _plain_fp32_factor(layer.lora_B[adapter])
        and layer.r[adapter] <= MAX_FUSED_RANK
        and type(base) is nn.Linear
        and x.dtype in ACTIVATION_DTYPES
        and base.weight.dtype == x.dtype
        and (
            torch.get_autocast_dtype(x.device.type) == x.dtype
            if torch.is_autocast_enabled(x.device.type)
            else torch.get_float32_matmul_precision() == "highest"
        )
    ):
        return None
    return adapter


def _fused_lora_linear_forward(self: Linear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    adapter = None if args or kwargs else _fused_adapter(self, x)
    if adapter is None:
        return _UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    return lora_linear_add(
        self.base_layer(x),
        x,
        self.lora_A[adapter].weight,
        self.lora_B[adapter].weight,
        self.scaling[adapter],
        autocast=torch.is_autocast_enabled(x.device.type),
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
