"""PEFT's LoRA ``Linear`` on the fused ``addmm`` forward (``halo/models/lora_linear.py``) against PEFT's own forward and
an fp64 copy: the output no worse than PEFT's, the gradients bit for bit under a power-of-two scaling, every layer
or call the fast path does not serve on PEFT's forward, and a tiny LoRA model's loss and gradients under both
checkpointing modes."""

from __future__ import annotations

import contextlib
import copy
import os
from unittest import mock

import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from halo.models import lora_linear
from halo.models.lora_linear import patch_lora_linear_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

KNOB = "HALO_LORA_ADDMM"
# An output holds under this or ``STOCK_ERROR_RATIO`` times what PEFT's form loses at the same dtype against fp64.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 4e-3}
STOCK_ERROR_RATIO = 1.5
CONTROL_MARGIN = 10.0
# (in, out, rank, alpha): the release's q and gate widths at r64 and alpha 128, and odd ones with a scaling of 5/3.
LAYOUTS = ((6656, 4096, 64, 128), (6656, 19968, 64, 128), (300, 1100, 3, 5))
ROWS = ((1, 1), (2, 19), (1, 1024))
MODEL_FP32_TOL = 1e-5
_LORA_TARGETS = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)


@contextlib.contextmanager
def knob(value: str):
    previous = os.environ.get(KNOB)
    os.environ[KNOB] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(KNOB, None)
        else:
            os.environ[KNOB] = previous


def _layer(in_features: int, out_features: int, rank: int, alpha: int, dtype: torch.dtype, **lora) -> nn.Module:
    torch.manual_seed(in_features + out_features)
    base = nn.Sequential()
    base.add_module("proj", nn.Linear(in_features, out_features, bias=False))
    model = get_peft_model(base, LoraConfig(r=rank, lora_alpha=alpha, target_modules=["proj"], **lora))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(std=0.02)
    return model.to(device="cuda", dtype=dtype)


def _vjp(model: nn.Module, x: torch.Tensor, mode: str, calls: int = 1):
    """Output, input gradient and adapter gradients under a fixed cotangent; in mode ``1`` the fast path must run."""
    model.zero_grad()
    x = x.detach().clone().requires_grad_()
    with (
        knob(mode),
        mock.patch.object(lora_linear._ScaledAddmm, "apply", wraps=lora_linear._ScaledAddmm.apply) as fast,
    ):
        out = model(x)
    if mode == "1":
        assert fast.call_count == calls, f"{fast.call_count} fast calls, expected {calls}"
    cotangent = torch.randn(out.shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
    out.backward(cotangent.to(out.dtype))
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return out.detach(), x.grad, grads


def _inputs(in_features: int, rows: tuple[int, int], dtype: torch.dtype) -> torch.Tensor:
    return torch.randn(*rows, in_features, generator=torch.Generator(device="cuda").manual_seed(3), device="cuda").to(
        dtype
    )


def test_output_matches_fp64_no_worse_than_peft(dtype):
    for in_features, out_features, rank, alpha in LAYOUTS:
        model = _layer(in_features, out_features, rank, alpha, dtype)
        for rows in ROWS:
            x = _inputs(in_features, rows, dtype)
            reference = _vjp(copy.deepcopy(model).double(), x.double(), "0")[0]
            stock, fused = _vjp(model, x, "0")[0], _vjp(model, x, "1")[0]
            bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * fro_rel_err(stock, reference))
            worst = fro_rel_err(fused, reference)
            assert worst <= bound, f"{in_features}->{out_features} r{rank} {rows} {dtype}: {worst:.2e} > {bound:.2e}"


def test_gradients_are_peft_bit_for_bit_under_a_power_of_two_scaling(dtype):
    for in_features, out_features, rank, alpha in LAYOUTS[:2]:
        model = _layer(in_features, out_features, rank, alpha, dtype)
        for rows in ROWS:
            x = _inputs(in_features, rows, dtype)
            _, stock_dx, stock = _vjp(model, x, "0")
            _, fused_dx, fused = _vjp(model, x, "1")
            assert stock.keys() == fused.keys() and any("lora_B" in n for n in fused)
            assert torch.equal(stock_dx, fused_dx), f"input gradient {rows} {dtype}"
            for name in stock:
                assert torch.equal(stock[name], fused[name]), f"{name} {rows} {dtype}"


def test_gradients_match_fp64_under_another_scaling():
    in_features, out_features, rank, alpha = LAYOUTS[2]
    model = _layer(in_features, out_features, rank, alpha, torch.float32)
    x = _inputs(in_features, (2, 19), torch.float32)
    _, ref_dx, reference = _vjp(copy.deepcopy(model).double(), x.double(), "0")
    _, fused_dx, fused = _vjp(model, x, "1")
    assert fro_rel_err(fused_dx, ref_dx) <= FLOORS[torch.float32]
    for name in reference:
        assert fro_rel_err(fused[name], reference[name]) <= FLOORS[torch.float32], name


def test_a_lost_scaling_fails_the_comparison():
    model = _layer(300, 1100, 3, 5, torch.float32)
    x = _inputs(300, (2, 19), torch.float32)
    _, stock_dx, stock = _vjp(model, x, "0")
    real_addmm = torch.addmm

    def unscaled(*args, alpha=1, **kwargs):
        return real_addmm(*args, **kwargs)

    with mock.patch.object(lora_linear.torch, "addmm", unscaled):
        _, _, broken = _vjp(model, x, "1")
    name = next(n for n in stock if "lora_B" in n)
    wrong = fro_rel_err(broken[name], stock[name])
    assert wrong > CONTROL_MARGIN * FLOORS[torch.float32], f"an unscaled backward scored {wrong:.2e}"


def test_calls_the_fast_path_does_not_serve_run_peft():
    x = _inputs(300, (2, 19), torch.bfloat16)

    def fast_calls(model, x, mode="1", **kwargs):
        with knob(mode), mock.patch.object(lora_linear._ScaledAddmm, "apply") as fast:
            with contextlib.suppress(Exception):
                model(x, **kwargs)
        return fast.call_count

    plain = _layer(300, 1100, 3, 5, torch.bfloat16)
    assert fast_calls(plain, x) == 1
    assert fast_calls(plain, x, "0") == 0, "the knob off"
    assert fast_calls(plain.cpu(), x.cpu()) == 0, "off CUDA"
    plain.cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        assert fast_calls(plain, x) == 0, "another autocast dtype"
    assert fast_calls(_layer(300, 1100, 3, 5, torch.bfloat16, use_dora=True), x) == 0, "DoRA"
    assert fast_calls(_layer(300, 1100, 3, 5, torch.bfloat16, lora_bias=True), x) == 0, "an adapter bias"
    merged = _layer(300, 1100, 3, 5, torch.bfloat16)
    merged.merge_adapter()
    assert fast_calls(merged, x) == 0, "merged"
    disabled = _layer(300, 1100, 3, 5, torch.bfloat16)
    with disabled.disable_adapter():
        assert fast_calls(disabled, x) == 0, "adapters disabled"
    wider = _layer(300, 1100, 3, 5, torch.bfloat16)
    for name, p in wider.named_parameters():
        if "lora_" in name:
            p.data = p.data.float()
    assert fast_calls(wider, x) == 0, "fp32 adapters on a bf16 base"


def test_several_active_adapters_chain_on_the_fast_path(dtype):
    model = _layer(300, 1100, 4, 8, dtype)
    model.add_adapter("second", LoraConfig(r=8, lora_alpha=32, target_modules=["proj"]))
    model.base_model.set_adapter(["default", "second"])
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(std=0.02)
            if "lora_" in name:
                p.requires_grad_(True)
    model.to(device="cuda", dtype=dtype)
    x = _inputs(300, (2, 19), dtype)
    reference = _vjp(copy.deepcopy(model).double(), x.double(), "0")[0]
    stock_out, stock_dx, stock = _vjp(model, x, "0")
    fused_out, fused_dx, fused = _vjp(model, x, "1", calls=2)
    bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * fro_rel_err(stock_out, reference))
    assert fro_rel_err(fused_out, reference) <= bound
    assert sum("lora_B" in n for n in fused) == 2 and stock.keys() == fused.keys()
    assert torch.equal(stock_dx, fused_dx)
    for name in stock:
        assert torch.equal(stock[name], fused[name]), name


def test_a_strided_result_takes_the_out_of_place_addmm():
    torch.manual_seed(0)
    result = torch.randn(40, 24, device="cuda").t()
    h, weight = torch.randn(24, 3, device="cuda"), torch.randn(40, 3, device="cuda")
    expected = result + 2.0 * h @ weight.t()
    before = result.clone()
    out = lora_linear._ScaledAddmm.apply(result, h, weight, 2.0)
    assert torch.allclose(out, expected, rtol=1e-6, atol=1e-6) and torch.equal(result, before)


def _model() -> nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(device="cuda", dtype=torch.float32)
    torch.manual_seed(3)
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=_LORA_TARGETS))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(std=0.02)
    return model


def _loss_and_grads(model, mode: str, calls: int):
    vocab = model.config.text_config.vocab_size
    ids = torch.randint(3, vocab, (2, 40), generator=torch.Generator().manual_seed(7)).cuda()
    model.zero_grad()
    with (
        knob(mode),
        mock.patch.object(lora_linear._ScaledAddmm, "apply", wraps=lora_linear._ScaledAddmm.apply) as fast,
    ):
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        loss.backward()
    assert fast.call_count == (calls if mode == "1" else 0), f"{fast.call_count} fast calls, expected {calls}"
    return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_a_lora_model_matches_peft_under_checkpointing(reentrant):
    model = _model()
    adapted = sum(1 for m in model.modules() if isinstance(m, lora_linear.LoraLinear))
    assert adapted == 7 * model.config.text_config.num_hidden_layers
    stock_loss, stock = _loss_and_grads(model, "0", 0)
    fused_loss, fused = _loss_and_grads(model, "1", adapted)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    model.enable_input_require_grads()
    model.train()
    checkpointed_loss, checkpointed = _loss_and_grads(model, "1", 2 * adapted)
    for loss, grads in ((fused_loss, fused), (checkpointed_loss, checkpointed)):
        assert abs(loss - stock_loss) <= MODEL_FP32_TOL * abs(stock_loss)
        assert grads.keys() == stock.keys() and any("lora_A" in n for n in grads)
        for name in stock:
            assert fro_rel_err(grads[name], stock[name]) <= MODEL_FP32_TOL, name


@gpu_test_main(exact_world_size=1, prefix="lora_linear_addmm", partial_state=False)
def run(ctx) -> dict:
    patch_lora_linear_forward()
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        record_check(checks, f"output[{dtype}]", lambda: test_output_matches_fp64_no_worse_than_peft(dtype))
        record_check(
            checks,
            f"bitwise_grads[{dtype}]",
            lambda: test_gradients_are_peft_bit_for_bit_under_a_power_of_two_scaling(dtype),
        )
    record_check(checks, "other_scaling", test_gradients_match_fp64_under_another_scaling)
    record_check(checks, "negative_control", test_a_lost_scaling_fails_the_comparison)
    record_check(checks, "unserved_calls", test_calls_the_fast_path_does_not_serve_run_peft)
    for dtype in FLOORS:
        record_check(
            checks, f"several_adapters[{dtype}]", lambda: test_several_active_adapters_chain_on_the_fast_path(dtype)
        )
    record_check(checks, "strided_result", test_a_strided_result_takes_the_out_of_place_addmm)
    for reentrant in (True, False):
        record_check(
            checks,
            f"model[reentrant={reentrant}]",
            lambda: test_a_lora_model_matches_peft_under_checkpointing(reentrant),
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
