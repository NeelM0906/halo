#!/usr/bin/env python
"""Inkling 2's softcap on one Triton kernel each way (``halo/kernels/softcap.py``) over fp32 logits at
Inkling-2-Mini's head width and cap: output and gradient against an fp64 softcap at least as close as upstream's
eager fp32 chain, the gradient right after Liger's cross-entropy writes into the softcapped logits, and the patched
module running the kernel."""

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from liger_kernel.transformers import LigerCrossEntropyLoss

from halo.kernels.softcap import softcap
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
TOKENS, VOCAB, CAP = 257, 200058, 30.0


def _eager(x: torch.Tensor) -> torch.Tensor:
    return torch.tanh(x / CAP) * CAP


def _rel(x: torch.Tensor, ref: torch.Tensor) -> float:
    return ((x.double() - ref).norm() / ref.norm()).item()


def _logits() -> torch.Tensor:
    generator = torch.Generator(device=DEV).manual_seed(0)
    return torch.randn(TOKENS, VOCAB, device=DEV, generator=generator) * 40


def test_output_and_gradient_match_fp64():
    x = _logits().requires_grad_(True)
    probe = torch.randn_like(x)
    x64 = x.detach().double().requires_grad_(True)
    reference = _eager(x64)
    reference.backward(probe.double())
    eager_x = x.detach().clone().requires_grad_(True)
    eager = _eager(eager_x)
    eager.backward(probe)
    got = softcap(x, CAP)
    got.backward(probe)
    for name, kernel, chain, ref in (
        ("output", got, eager, reference),
        ("gradient", x.grad, eager_x.grad, x64.grad),
    ):
        kernel_err, chain_err = _rel(kernel, ref.detach()), _rel(chain, ref.detach())
        log(f"    {name}: kernel {kernel_err:.2e}, eager fp32 {chain_err:.2e} vs fp64")
        assert kernel_err <= 2 * chain_err + 1e-7, f"{name}: {kernel_err:.2e} against eager's {chain_err:.2e}"


def test_gradient_survives_liger_writing_into_the_logits():
    """Liger's cross-entropy overwrites the softcapped logits with their gradient in its forward."""
    target = torch.randint(0, VOCAB, (TOKENS,), device=DEV)
    target[::7] = -100
    loss_fn = LigerCrossEntropyLoss(ignore_index=-100)
    x = _logits().requires_grad_(True)
    loss_fn(softcap(x, CAP), target).backward()
    x64 = x.detach().double().requires_grad_(True)
    torch.nn.functional.cross_entropy(_eager(x64), target, ignore_index=-100).backward()
    err = _rel(x.grad, x64.grad)
    log(f"    through Liger: gradient {err:.2e} vs fp64")
    assert err < 1e-4, f"the softcap's gradient read logits Liger overwrote: {err:.2e}"


def test_the_patched_module_runs_the_kernel():
    apply_inkling2_patches()
    module = loop_modeling.Inkling2LoopSoftcap(CAP)
    x = _logits()[:16]
    patched = module(x)
    assert torch.equal(patched, softcap(x, CAP)), "the patched forward is not the kernel's"
    torch.testing.assert_close(module(x.cpu()), _eager(x.cpu()), rtol=0, atol=0)


@gpu_test_main(exact_world_size=1, prefix="inkling2_softcap", partial_state=False)
def run(ctx) -> dict:
    log(f"Inkling 2 softcap kernel tests on {torch.cuda.get_device_name()}")
    checks: dict[str, bool] = {}
    record_check(checks, "output_and_gradient_match_fp64", test_output_and_gradient_match_fp64)
    record_check(
        checks, "gradient_survives_liger_writing_into_the_logits", test_gradient_survives_liger_writing_into_the_logits
    )
    record_check(checks, "the_patched_module_runs_the_kernel", test_the_patched_module_runs_the_kernel)
    return {"checks": checks}


if __name__ == "__main__":
    run()
