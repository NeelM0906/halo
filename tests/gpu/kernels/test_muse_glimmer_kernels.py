#!/usr/bin/env python
"""Muse Glimmer's decoder kernels against an fp64 copy of upstream's sandwich norm and MLP and upstream's own forwards,
forward and backward, then the tiny model with the kernels on and off under LoRA and both checkpointing modes, and
the kernels' compile count after the load-time warm-up."""

import contextlib
import copy
import os
from unittest import mock

import torch
from peft import LoraConfig, get_peft_model
from transformers.models.muse_glimmer import MuseGlimmerTextConfig, modeling_muse_glimmer

from halo.kernels import fused_glu
from halo.kernels import gated_residual as norm_kernels
from halo.kernels.gated_residual import grouped_rms_norm
from halo.model_loading.finalization import finalize_loaded_model
from halo.models import kernel_warmups
from halo.models.families import muse_glimmer as family
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, warm_muse_glimmer_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

KNOB = "HALO_MUSE_GLIMMER_KERNELS"
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what upstream's form loses at the same
# dtype against fp64, whichever is larger.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 4e-3}
STOCK_ERROR_RATIO = 1.5
# What a wrongly computed block must miss the same bound by.
CONTROL_MARGIN = 10.0
# Hidden and MLP widths: the tiny model's, one off the 512 tile, and the release's.
SHAPES = ((128, 256), (300, 1100), (6656, 19968))
ROW_SHAPES = ((1, 1), (2, 19), (1, 130))
# Both sandwich-norm epsilons of the release.
EPSILONS = (1e-5, 1e-8)
MODEL_FP32_LOSS_TOL = 1e-5
MODEL_FP32_GRAD_TOL = 1e-4
_LORA_RANK = 4
_LORA_TARGETS = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
_KERNEL_FUNCTIONS = (
    norm_kernels._norm_fwd_kernel,
    norm_kernels._norm_bwd_kernel,
    fused_glu._glu_fwd_kernel,
    fused_glu._glu_bwd_kernel,
)


@contextlib.contextmanager
def knob(value: str):
    previous = os.environ.get(KNOB)
    os.environ[KNOB] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(KNOB)
        else:
            os.environ[KNOB] = previous


def _block(hidden: int, width: int, eps: float, dtype: torch.dtype, *, trained: bool = True) -> torch.nn.Module:
    """A sandwich norm feeding the MLP, as a decoder layer's feed-forward half runs them."""
    config = MuseGlimmerTextConfig(hidden_size=hidden, intermediate_size=width, hidden_activation="silu")
    torch.manual_seed(hidden + width)
    block = torch.nn.Sequential(
        modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(hidden, eps=eps),
        modeling_muse_glimmer.MuseGlimmerTextMLP(config),
    ).cuda()
    with torch.no_grad():
        block[0].weight.normal_(std=0.3)
        for linear in (block[1].gate_proj, block[1].up_proj, block[1].down_proj):
            linear.weight.normal_(std=linear.in_features**-0.5)
    return block.to(dtype).requires_grad_(trained)


def _vjp(block: torch.nn.Module, x: torch.Tensor, mode: str):
    """Output, input gradient and parameter gradients of one block for a fixed cotangent."""
    block = copy.deepcopy(block)
    block.zero_grad()
    x = x.detach().clone().requires_grad_()
    with knob(mode):
        out = block(x)
    cotangent = torch.randn(out.shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
    out.backward(cotangent.to(out.dtype))
    grads = {name: p.grad for name, p in block.named_parameters() if p.grad is not None}
    return out.detach(), x.grad, grads


def _inputs(hidden: int, rows: tuple[int, int], dtype: torch.dtype) -> torch.Tensor:
    x = torch.randn(*rows, hidden, generator=torch.Generator(device="cuda").manual_seed(3), device="cuda")
    x[0, 0] = 0  # A row of zeros, which the norm's epsilon alone keeps finite.
    return x.to(dtype)


def _worst(candidate, reference) -> float:
    out, dx, grads = candidate
    ref_out, ref_dx, ref_grads = reference
    assert grads.keys() == ref_grads.keys()
    return max(
        fro_rel_err(tensor, ref)
        for tensor, ref in [(out, ref_out), (dx, ref_dx), *((grads[n], ref_grads[n]) for n in grads)]
        if ref.norm() > 0
    )


def _compare(hidden, width, eps, rows, dtype):
    block = _block(hidden, width, eps, dtype)
    x = _inputs(hidden, rows, dtype)
    reference = _vjp(copy.deepcopy(block).double(), x.double(), "0")
    stock = _vjp(block, x, "0")
    fused = _vjp(block, x, "1")
    return _worst(fused, reference), _worst(stock, reference), (block, x, reference)


def test_block_matches_fp64_no_worse_than_upstream(dtype):
    for hidden, width in SHAPES:
        for eps in EPSILONS:
            for rows in ROW_SHAPES:
                fused, stock, _ = _compare(hidden, width, eps, rows, dtype)
                bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * stock)
                assert fused <= bound, f"H={hidden} M={width} eps={eps} rows={rows} {dtype}: {fused:.2e} > {bound:.2e}"


def test_the_kernel_path_runs_for_trained_and_frozen_weights():
    for trained in (True, False):
        block = _block(300, 1100, 1e-5, torch.bfloat16, trained=trained)
        x = _inputs(300, (2, 19), torch.bfloat16)
        with (
            mock.patch.object(family, "grouped_rms_norm", wraps=grouped_rms_norm) as norm,
            mock.patch.object(fused_glu._FusedGLU, "apply", wraps=fused_glu._FusedGLU.apply) as glu,
        ):
            _, dx, grads = _vjp(block, x, "1")
        assert norm.call_count == 1 and glu.call_count == 1, f"trained={trained}: the kernel path did not run"
        assert dx.abs().sum() > 0
        assert bool(grads) == trained
        assert all(g.abs().sum() > 0 for g in grads.values()), "a weight gradient is zero"


def test_calls_the_kernels_cannot_serve_run_upstream():
    block = _block(300, 1100, 1e-5, torch.bfloat16)
    x = _inputs(300, (2, 19), torch.bfloat16)
    with mock.patch.object(family, "grouped_rms_norm", wraps=grouped_rms_norm) as norm:
        with knob("0"):
            block(x)
        with knob("1"), torch.autocast("cuda", dtype=torch.float16):
            block(x)
        with knob("1"):
            copy.deepcopy(block).cpu()(x.cpu())
    assert norm.call_count == 0, f"{norm.call_count} calls ran the kernels off their scope"


def test_negative_controls_fail_the_comparison():
    fused, stock, (block, x, reference) = _compare(300, 1100, 1e-5, (2, 19), torch.bfloat16)
    bound = max(FLOORS[torch.bfloat16], STOCK_ERROR_RATIO * stock)
    assert fused <= bound
    flipped = copy.deepcopy(block)
    with torch.no_grad():
        flipped[0].weight.add_(1.0)
    wrong = _worst(_vjp(flipped, x, "1"), reference)
    assert wrong > CONTROL_MARGIN * bound, f"a shifted norm weight scored {wrong:.2e} against {bound:.2e}"

    def lost_gradients(ctx, grad_out):
        return (torch.zeros_like(ctx.saved_tensors[0]), None, None, None)

    with mock.patch.object(norm_kernels._GroupedRMSNorm, "backward", lost_gradients):
        broken = _worst(_vjp(block, x, "1"), reference)
    assert broken > CONTROL_MARGIN * bound, f"a lost norm backward scored {broken:.2e} against {bound:.2e}"


def test_runs_repeat_bitwise():
    block = _block(300, 1100, 1e-5, torch.bfloat16)
    x = _inputs(300, (2, 130), torch.bfloat16)
    first, second = _vjp(block, x, "1"), _vjp(block, x, "1")
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    assert all(torch.equal(first[2][name], second[2][name]) for name in first[2])


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


def _model(dtype: torch.dtype) -> torch.nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(device="cuda", dtype=dtype)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm):
                module.weight.normal_(std=0.3)
    return model


# Triton specializes an integer argument on divisibility by 16, so 512 and 4096 are in beside the odd counts.
ROW_COUNTS = ((1, 1), (1, 37), (1, 512), (3, 513), (1, 2049), (1, 4096))


def test_no_compile_after_the_warm_up_for_any_row_count():
    model = _model(torch.bfloat16)
    layer = model.model.language_model.layers[0]
    block = torch.nn.Sequential(layer.pre_feedforward_layernorm, layer.mlp)
    _clear_kernel_caches()
    with knob("1"):
        warm_muse_glimmer_kernels(model)
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    hidden = layer.mlp.hidden_size
    for rows in ROW_COUNTS:
        _vjp(block, _inputs(hidden, rows, torch.bfloat16), "1")
        _vjp(block.requires_grad_(False), _inputs(hidden, rows, torch.bfloat16), "1")
        block.requires_grad_(True)
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"


def test_a_removed_warm_up_is_caught_by_the_count():
    """Negative control: with no warm-up the first step compiles, so the count above would fail."""
    block = _block(128, 256, 1e-5, torch.bfloat16)
    _clear_kernel_caches()
    _vjp(block, _inputs(128, (1, 37), torch.bfloat16), "1")
    assert _compiled_binaries() > 0


def _batch(model) -> dict:
    vocab = model.config.text_config.vocab_size
    ids = torch.randint(3, vocab, (2, 40), generator=torch.Generator().manual_seed(7)).cuda()
    attention_mask = torch.ones_like(ids)
    attention_mask[1, 30:] = 0
    labels = ids.masked_fill(attention_mask == 0, -100)
    return {"input_ids": ids, "attention_mask": attention_mask, "labels": labels}


def _decoder_counts(model) -> int:
    return sum(isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer) for m in model.modules())


def _loss_and_grads(model, batch: dict, mode: str, *, recomputed: bool = False):
    """Loss and gradients of one step. In mode ``1`` every sandwich norm and MLP must have run the kernels (again in
    its layer's checkpoint recompute when ``recomputed``), so a silent fallback cannot make the modes agree."""
    model.zero_grad()
    with knob(mode), mock.patch.object(family, "grouped_rms_norm", wraps=grouped_rms_norm) as norm:
        loss = model(use_cache=False, **batch).loss
        loss.backward()
    if mode == "1":
        expected = 4 * _decoder_counts(model) * (2 if recomputed else 1)
        assert norm.call_count == expected, f"{norm.call_count} of {expected} sandwich norms ran the kernels"
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.item(), grads


def _assert_models_agree(model, batch: dict, label: str) -> None:
    stock_loss, stock = _loss_and_grads(model, batch, "0")
    loss, grads = _loss_and_grads(model, batch, "1")
    assert abs(loss - stock_loss) <= MODEL_FP32_LOSS_TOL * abs(stock_loss), (label, loss, stock_loss)
    assert grads.keys() == stock.keys()
    worst = max(fro_rel_err(grads[n], g) for n, g in stock.items() if g.norm() > 0)
    assert worst < MODEL_FP32_GRAD_TOL, f"{label}: {worst:.2e}"


def test_model_matches_upstream(model):
    _assert_models_agree(model, _batch(model), "full")


def test_lora_gradients_flow_through_the_kernels(model):
    torch.manual_seed(3)
    peft_model = get_peft_model(copy.deepcopy(model), LoraConfig(r=_LORA_RANK, target_modules=_LORA_TARGETS))
    batch = _batch(peft_model)
    _, grads = _loss_and_grads(peft_model, batch, "1")
    adapters = {n: g for n, g in grads.items() if "lora_" in n}
    assert adapters and any(g.abs().sum() > 0 for g in adapters.values())
    _assert_models_agree(peft_model, batch, "lora")


def test_checkpointing_matches_the_plain_backward(model, reentrant):
    batch = _batch(model)
    _, plain = _loss_and_grads(model, batch, "1")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    model.train()
    try:
        _, checkpointed = _loss_and_grads(model, batch, "1", recomputed=True)
    finally:
        model.gradient_checkpointing_disable()
        model.eval()
    assert checkpointed.keys() == plain.keys()
    worst = max(fro_rel_err(checkpointed[n], g) for n, g in plain.items() if g.norm() > 0)
    assert worst < MODEL_FP32_GRAD_TOL, f"reentrant={reentrant}: {worst:.2e}"


def test_finalizing_a_loaded_model_leaves_nothing_to_compile_in_a_step():
    model = _model(torch.bfloat16)
    kernel_warmups.register_kernel_warmup(warm_muse_glimmer_kernels)
    _clear_kernel_caches()
    with knob("1"):
        finalize_loaded_model(model)
    warm = _compiled_binaries()
    assert warm > 0, "finalizing warmed no kernel"
    _loss_and_grads(model, _batch(model), "1")
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after finalizing"


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_kernels", partial_state=False)
def run(ctx) -> dict:
    apply_muse_glimmer_patches()
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        record_check(checks, f"matches_fp64[{dtype}]", lambda: test_block_matches_fp64_no_worse_than_upstream(dtype))
    record_check(checks, "trained_and_frozen", test_the_kernel_path_runs_for_trained_and_frozen_weights)
    record_check(checks, "unserved_calls", test_calls_the_kernels_cannot_serve_run_upstream)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_row_count)
    record_check(checks, "no_warm_up_compiles_in_a_step", test_a_removed_warm_up_is_caught_by_the_count)
    model = _model(torch.float32).eval()
    record_check(checks, "model", lambda: test_model_matches_upstream(model))
    record_check(checks, "lora", lambda: test_lora_gradients_flow_through_the_kernels(model))
    for reentrant in (True, False):
        record_check(
            checks,
            f"checkpointing[reentrant={reentrant}]",
            lambda: test_checkpointing_matches_the_plain_backward(model, reentrant),
        )
    record_check(checks, "finalizing_warms", test_finalizing_a_loaded_model_leaves_nothing_to_compile_in_a_step)
    return {"checks": checks}


if __name__ == "__main__":
    run()
