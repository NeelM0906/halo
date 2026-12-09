#!/usr/bin/env python
"""The aligned output head at Inkling-2-Mini's LM head shape (2304 to 200,058) in bf16: logits and both gradients
against an fp64 head and against ``F.linear``, the fallbacks running ``F.linear`` bit for bit, and the split GEMMs
running faster than the unaligned one."""

import os
from unittest import mock

import torch
import torch.nn.functional as F
import triton
from torch import nn

from halo.models.aligned_head import apply_aligned_output_head
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN, VOCAB, TOKENS = 2304, 200058, 1024


class _Model(nn.Module):
    def __init__(self, head: nn.Module):
        super().__init__()
        self.head = head

    def get_output_embeddings(self) -> nn.Module:
        return self.head


def _head(requires_grad: bool) -> nn.Linear:
    torch.manual_seed(0)
    head = nn.Linear(HIDDEN, VOCAB, bias=False, device=DEV, dtype=torch.bfloat16)
    nn.init.normal_(head.weight, std=HIDDEN**-0.5)
    head.weight.requires_grad_(requires_grad)
    assert apply_aligned_output_head(_Model(head))
    return head


def _rel(x: torch.Tensor, ref: torch.Tensor) -> float:
    return ((x.double() - ref).norm() / ref.norm()).item()


def test_logits_and_gradients_match_fp64():
    head = _head(requires_grad=True)
    hidden = torch.randn(2, TOKENS // 2, HIDDEN, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn(2, TOKENS // 2, VOCAB, device=DEV, dtype=torch.bfloat16)
    logits = head(hidden)
    assert logits.stride(-2) == VOCAB // 8 * 8 + 8, f"the aligned path was not taken: strides {logits.stride()}"
    logits.backward(grad)

    hidden64 = hidden.detach().double().requires_grad_(True)
    weight64 = head.weight.detach().double().requires_grad_(True)
    reference = F.linear(hidden64, weight64)
    reference.backward(grad.double())
    plain = F.linear(hidden.detach(), head.weight.detach())
    for name, got, ref, bf16 in (
        ("logits", logits, reference, plain),
        ("hidden grad", hidden.grad, hidden64.grad, grad.flatten(0, 1) @ head.weight.detach()),
        ("weight grad", head.weight.grad, weight64.grad, grad.flatten(0, 1).t() @ hidden.detach().flatten(0, 1)),
    ):
        got_err, plain_err = _rel(got, ref.detach()), _rel(bf16.view_as(ref), ref.detach())
        log(f"    {name}: aligned {got_err:.2e}, plain bf16 {plain_err:.2e} vs fp64")
        assert got_err <= 1.25 * plain_err + 1e-5, f"{name}: {got_err:.2e} against plain bf16's {plain_err:.2e}"


def test_logits_feed_the_upstream_cast_and_a_flat_view():
    """Inkling's head casts the logits to fp32 and the loss flattens their rows, both over the padded rows."""
    head = _head(requires_grad=False)
    hidden = torch.randn(2, 64, HIDDEN, device=DEV, dtype=torch.bfloat16)
    logits = head(hidden)
    assert not logits.is_contiguous(), "the aligned path was not taken"
    flat = logits.float().view(-1, VOCAB)
    assert flat.is_contiguous() and torch.equal(flat, logits.contiguous().view(-1, VOCAB).float())
    # Another kernel than F.linear's, so equal to within bf16 rounding rather than bit for bit.
    torch.testing.assert_close(flat, F.linear(hidden, head.weight).float().view(-1, VOCAB), rtol=1.6e-2, atol=1e-2)


def test_fallbacks_run_f_linear_bit_for_bit():
    head = _head(requires_grad=False)
    hidden = torch.randn(64, HIDDEN, device=DEV, dtype=torch.bfloat16)
    expected = F.linear(hidden, head.weight)
    with mock.patch.dict(os.environ, {"HALO_ALIGNED_HEAD": "0"}):
        off = head(hidden)
    with torch.autocast("cuda", dtype=torch.float16):
        autocast = head(hidden)
    fp32 = head.float()(hidden.float())
    assert torch.equal(off, expected) and off.is_contiguous(), "knob off"
    assert autocast.dtype == torch.float16 and torch.equal(autocast, F.linear(hidden.half(), head.weight.half()))
    assert fp32.is_contiguous() and fp32.dtype == torch.float32, "fp32 is not served"


def test_faster_than_the_unaligned_gemm():
    head = _head(requires_grad=False)
    hidden = torch.randn(4096, HIDDEN, device=DEV, dtype=torch.bfloat16)
    aligned = triton.testing.do_bench(lambda: head(hidden), warmup=5, rep=40)
    plain = triton.testing.do_bench(lambda: F.linear(hidden, head.weight), warmup=5, rep=40)
    log(f"    4,096 tokens: aligned {aligned:.2f} ms, F.linear {plain:.2f} ms")
    assert aligned < 0.75 * plain, f"aligned {aligned:.2f} ms against {plain:.2f} ms"


@gpu_test_main(exact_world_size=1, prefix="aligned_head", partial_state=False)
def run(ctx) -> dict:
    log(f"Aligned output head tests on {torch.cuda.get_device_name()}")
    checks: dict[str, bool] = {}
    record_check(checks, "logits_and_gradients_match_fp64", test_logits_and_gradients_match_fp64)
    record_check(
        checks, "logits_feed_the_upstream_cast_and_a_flat_view", test_logits_feed_the_upstream_cast_and_a_flat_view
    )
    record_check(checks, "fallbacks_run_f_linear_bit_for_bit", test_fallbacks_run_f_linear_bit_for_bit)
    record_check(checks, "faster_than_the_unaligned_gemm", test_faster_than_the_unaligned_gemm)
    return {"checks": checks}


if __name__ == "__main__":
    run()
