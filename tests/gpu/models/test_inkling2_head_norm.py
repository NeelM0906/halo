#!/usr/bin/env python
"""Inkling 2's per-head norms on the fused kernels against upstream's forwards at Inkling-2-Mini's shapes, 8,192
tokens in bf16 over two packed documents: the query clip with its scale (sliding layers) and with the log scale (full
layers), the key clip, the value RMS norm and the relative-logit clip, in outputs and in the gradients of the input
and the scale. About half the vectors exceed the threshold, so the clipped and the passed-through branches both run."""

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.models.families.inkling2 import (
    _l2_clip_forward,
    _log_scaled_l2_clip_forward,
    _scaled_l2_clip_forward,
    _unweighted_rms_norm_forward,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
TOKENS = 8192
CONFIG = loop_modeling.Inkling2LoopTextConfig()


def _inputs(heads: int, head_dim: int, threshold: float, generator) -> torch.Tensor:
    # Norms spread around the threshold.
    x = torch.randn(1, TOKENS, heads, head_dim, device=DEV, generator=generator)
    x = x * (threshold / head_dim**0.5) * torch.rand(1, TOKENS, heads, 1, device=DEV, generator=generator) * 2
    return x.to(torch.bfloat16).requires_grad_()


def _scored(forward, module, x, extra, probe):
    x.grad = None
    module.zero_grad(set_to_none=True)
    out = forward(module, x, *extra)
    (out.float() * probe).sum().backward()
    grads = [x.grad.float()] + [p.grad.float() for p in module.parameters() if p.grad is not None]
    return [out.float(), *grads]


def _check(name, module, patch, heads, head_dim, threshold, extra=()) -> None:
    generator = torch.Generator(device=DEV).manual_seed(len(name))
    for param in module.parameters():
        torch.nn.init.uniform_(param, 0.5, 1.5, generator=generator)
    upstream = type(module).forward
    assert not hasattr(upstream, "__wrapped__"), f"{name}: the class already holds the patched forward"
    patched = patch(upstream)
    x = _inputs(heads, head_dim, threshold, generator)
    probe = torch.randn(x.shape, device=DEV, generator=generator)
    want = _scored(upstream, module, x, extra, probe)
    got = _scored(patched, module, x, extra, probe)
    assert len(got) == len(want), f"{name}: {len(got)} outputs and gradients against upstream's {len(want)}"
    for label, g, w in zip(("output", "input grad", "scale grad"), got, want, strict=False):
        scale = w.abs().max()
        # bf16 outputs: a one-ulp flip where the fp32 sums round apart; the scale's gradient sums every token.
        torch.testing.assert_close(g / scale, w / scale, rtol=0, atol=1e-2 if label != "scale grad" else 1e-3)
    log(f"  {name}: outputs and gradients match upstream")


def run_checks() -> dict[str, callable]:
    positions = torch.cat([torch.arange(5000), torch.arange(TOKENS - 5000)]).to(DEV)[None] * 4
    heads, head_dim, d_rel = CONFIG.swa_num_attention_heads, CONFIG.head_dim, CONFIG.d_rel
    clip = CONFIG.qk_l2_clip_threshold
    return {
        "query_scaled_clip": lambda: _check(
            "query scaled clip",
            loop_modeling.Inkling2LoopScaledL2Clip(heads, head_dim, clip).to(DEV),
            _scaled_l2_clip_forward,
            heads,
            head_dim,
            clip,
        ),
        "query_log_scaled_clip": lambda: _check(
            "query log-scaled clip",
            loop_modeling.Inkling2LoopLogScaledL2Clip(CONFIG, heads, head_dim, clip).to(DEV),
            _log_scaled_l2_clip_forward,
            heads,
            head_dim,
            clip,
            (positions,),
        ),
        "key_clip": lambda: _check(
            "key clip", loop_modeling.Inkling2LoopL2Clip(clip), _l2_clip_forward, 8, head_dim, clip
        ),
        "value_rms_norm": lambda: _check(
            "value RMS norm",
            loop_modeling.Inkling2LoopUnweightedRMSNorm(CONFIG.rms_norm_eps),
            _unweighted_rms_norm_forward,
            8,
            head_dim,
            clip,
        ),
        "relative_logit_clip": lambda: _check(
            "relative-logit clip",
            loop_modeling.Inkling2LoopScaledL2Clip(heads, d_rel, CONFIG.rel_l2_clip_threshold).to(DEV),
            _scaled_l2_clip_forward,
            heads,
            d_rel,
            CONFIG.rel_l2_clip_threshold,
        ),
    }


@gpu_test_main(exact_world_size=1, prefix="inkling2_head_norm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for name, check in run_checks().items():
        record_check(checks, name, check)
    return {"checks": checks}


if __name__ == "__main__":
    run()
