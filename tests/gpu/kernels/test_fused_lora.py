#!/usr/bin/env python
"""PEFT's ``lora.Linear`` on the fused kernel against PEFT's own forward at Inkling-2-Mini's attention widths, 8,192
bf16 tokens, ranks 16 and 8, in each mode a trainer reaches: fp32 adapters in fp32, fp32 adapters under bf16
autocast, and bf16 adapters, as a bf16 SFT run holds them. Outputs and the gradients of the input and both factors.
Every call the kernel does not cover (dropout, adapters off, merged, two adapters, autocast to another dtype, factors
in a third dtype, TF32) still runs PEFT's forward."""

from contextlib import nullcontext

import torch
import torch.nn as nn
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear

from halo.models import fused_lora
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
TOKENS = 8192
CONFIG = loop_modeling.Inkling2LoopTextConfig()
# name → (factor dtype, autocast)
MODES = {
    "fp32": (torch.float32, False),
    "autocast": (torch.float32, True),
    "bf16_factors": (torch.bfloat16, False),
}


class _Projections(nn.Module):
    def __init__(self):
        super().__init__()
        hidden, heads, head_dim = CONFIG.hidden_size, CONFIG.swa_num_attention_heads, CONFIG.head_dim
        self.q_proj = nn.Linear(hidden, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, 8 * head_dim, bias=False)
        self.relative_position_bias = nn.Linear(hidden, heads * CONFIG.d_rel, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, hidden, bias=False)


def _peft_model(rank: int, dropout: float = 0.0, factor_dtype: torch.dtype = torch.float32) -> nn.Module:
    torch.manual_seed(rank)
    config = LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=dropout,
        target_modules=["q_proj", "k_proj", "relative_position_bias", "o_proj"],
    )
    model = get_peft_model(_Projections().to(DEV, torch.bfloat16), config)
    for name, param in model.named_parameters():
        if "lora_" in name:
            # PEFT starts B at zero; a random B exercises every gradient.
            param.data = torch.randn_like(param, dtype=factor_dtype) * 0.02
    return model


def _layers(model: nn.Module) -> list[Linear]:
    return [module for module in model.modules() if type(module) is Linear]


def _scored(forward, layer: Linear, x: torch.Tensor, probe: torch.Tensor, autocast: bool) -> list[torch.Tensor]:
    x.grad = None
    layer.zero_grad(set_to_none=True)
    with torch.autocast(DEV, dtype=torch.bfloat16) if autocast else nullcontext():
        out = forward(layer, x)
    (out.float() * probe).sum().backward()
    factors = [layer.lora_A["default"].weight.grad, layer.lora_B["default"].weight.grad]
    return [out.float(), x.grad.float(), *(grad.float() for grad in factors)]


def _check_parity(rank: int, mode: str) -> None:
    factor_dtype, autocast = MODES[mode]
    model = _peft_model(rank, factor_dtype=factor_dtype)
    fused_lora.warm_fused_lora_kernels(model)
    generator = torch.Generator(device=DEV).manual_seed(rank)
    for layer in _layers(model):
        with torch.autocast(DEV, dtype=torch.bfloat16) if autocast else nullcontext():
            call = fused_lora._fused_call(layer, torch.empty(1, device=DEV, dtype=torch.bfloat16))
            assert call == ("default", mode != "fp32"), f"{mode}: fused call {call}"
        x = torch.randn(1, TOKENS, layer.in_features, device=DEV, generator=generator).bfloat16().requires_grad_()
        probe = torch.randn(1, TOKENS, layer.out_features, device=DEV, generator=generator)
        want = _scored(fused_lora._UPSTREAM_LORA_LINEAR_FORWARD, layer, x, probe, autocast)
        got = _scored(fused_lora._fused_lora_linear_forward, layer, x, probe, autocast)
        for label, g, w in zip(("output", "input grad", "A grad", "B grad"), got, want, strict=True):
            scale = w.abs().max()
            # bf16 output and input gradient: a one-ulp flip where the fp32 sums round apart. The factors sum every
            # token in fp32 in another order; in bf16 matmuls they also land in bf16.
            tol = 1e-2 if mode != "fp32" or label in ("output", "input grad") else 1e-4
            msg = f"rank {rank}, {mode}: {label}"
            torch.testing.assert_close(g / scale, w / scale, rtol=0, atol=tol, msg=msg)
    log(f"  rank {rank}, {mode}: {len(_layers(model))} layers match PEFT's forward")


def _check_fallbacks() -> None:
    x = torch.randn(4, CONFIG.hidden_size, device=DEV, dtype=torch.bfloat16)
    layer = _layers(_peft_model(16, dropout=0.1))[0]
    assert fused_lora._fused_call(layer, x) is None, "dropout took the fused path"

    model = _peft_model(16)
    layer = _layers(model)[0]
    assert fused_lora._fused_call(layer, x.float()) is None, "fp32 input over a bf16 layer took the fused path"
    with torch.autocast(DEV, dtype=torch.float16):
        assert fused_lora._fused_call(layer, x) is None, "fp16 autocast over a bf16 layer took the fused path"
    fp16_layer = _layers(_peft_model(16, factor_dtype=torch.float16))[0]
    assert fused_lora._fused_call(fp16_layer, x) is None, "fp16 factors over a bf16 layer took the fused path"
    torch.set_float32_matmul_precision("high")
    try:
        assert fused_lora._fused_call(layer, x) is None, "TF32 matmuls took the fused path"
    finally:
        torch.set_float32_matmul_precision("highest")
    with model.disable_adapter():
        assert fused_lora._fused_call(layer, x) is None, "disabled adapters took the fused path"
    model.add_adapter("second", LoraConfig(r=8, target_modules=["q_proj"]))
    layer.set_adapter(["default", "second"])
    assert fused_lora._fused_call(layer, x) is None, "two active adapters took the fused path"
    layer.set_adapter("default")
    layer.merge()
    assert fused_lora._fused_call(layer, x) is None, "a merged layer took the fused path"
    log("  every uncovered call runs PEFT's forward")


def _check_patch() -> None:
    fused_lora.patch_peft_lora_linear_forward()
    fused_lora.patch_peft_lora_linear_forward()
    try:
        assert Linear.forward is fused_lora._fused_lora_linear_forward, "the patch left PEFT's forward in place"
    finally:
        Linear.forward = fused_lora._UPSTREAM_LORA_LINEAR_FORWARD
    log("  the patch routes PEFT's Linear through the fused forward, idempotently")


@gpu_test_main(exact_world_size=1, prefix="fused_lora", partial_state=False)
def run(ctx) -> dict:
    torch.set_float32_matmul_precision("highest")
    checks: dict[str, bool] = {}
    for rank in (16, 8):
        for mode in MODES:
            record_check(checks, f"rank_{rank}_{mode}_parity", lambda rank=rank, mode=mode: _check_parity(rank, mode))
    record_check(checks, "fallbacks", _check_fallbacks)
    record_check(checks, "patch", _check_patch)
    return {"checks": checks}


if __name__ == "__main__":
    run()
