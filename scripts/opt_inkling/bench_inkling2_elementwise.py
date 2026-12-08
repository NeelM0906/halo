"""Time Inkling-2-Mini's short convolutions and output gate on one GPU, the patched forwards against upstream's,
forward and forward+backward apart, with the taps and projections frozen as under the row's LoRA.

    python scripts/opt_inkling/bench_inkling2_elementwise.py --seq 4096 --seq 16384"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
import triton

from halo.kernels import short_convolution as convolution
from halo.models.families.inkling2 import apply_inkling2_patches

HIDDEN, KV_HEADS, HEADS, HEAD_DIM, TAPS = 2304, 8, 24, 128, 4
UPSTREAM = {
    cls: cls.forward
    for cls in (
        loop_modeling.Inkling2LoopShortConvolution,
        loop_modeling.Inkling2LoopDynamicShortConvolution,
        loop_modeling.Inkling2LoopGatedOutputProjection,
    )
}


def _time(fn) -> float:
    return triton.testing.do_bench(fn, warmup=5, rep=50)


def _cases(seq: int):
    def leaf(*shape):
        return torch.randn(1, seq, *shape, device="cuda", dtype=torch.bfloat16).requires_grad_()

    post = loop_modeling.Inkling2LoopShortConvolution(HIDDEN, TAPS, 0, 0).cuda().bfloat16()
    key_value = loop_modeling.Inkling2LoopShortConvolution(KV_HEADS * HEAD_DIM, TAPS, 0, 0).cuda().float()
    dynamic = (
        loop_modeling.Inkling2LoopDynamicShortConvolution(KV_HEADS * HEAD_DIM, HIDDEN, KV_HEADS, TAPS, 0, 0)
        .cuda()
        .bfloat16()
    )
    gate = loop_modeling.Inkling2LoopGatedOutputProjection(SimpleNamespace(hidden_size=HIDDEN), HEADS, HEAD_DIM)
    gate = gate.cuda().bfloat16()
    for module in (post, key_value, dynamic, gate):
        module.requires_grad_(False)
        module.document_positions = torch.arange(seq, device="cuda").unsqueeze(0)
    return (
        ("post conv 2304", post, (leaf(HIDDEN),)),
        ("key/value conv 1024 fp32 taps", key_value, (leaf(KV_HEADS * HEAD_DIM),)),
        ("dynamic conv 1024/8", dynamic, (leaf(KV_HEADS * HEAD_DIM), leaf(HIDDEN))),
        ("output gate 3072 -> 2304", gate, (leaf(HEADS * HEAD_DIM), leaf(HIDDEN))),
    )


def _report(label: str, name: str, forward, inputs) -> None:
    grad = torch.randn_like(forward())
    fwd = _time(forward)
    both = _time(lambda: torch.autograd.grad(forward(), inputs, grad))
    print(f"  {label:32s} {name:8s} fwd {fwd:7.3f} ms  fwd+bwd {both:7.3f} ms", flush=True)


def _bench(seq: int) -> None:
    print(f"seq {seq}", flush=True)
    for label, module, inputs in _cases(seq):
        upstream = UPSTREAM[type(module)]
        _report(label, "upstream", lambda m=module, i=inputs, u=upstream: u(m, *i), inputs)
        _report(label, "patched", lambda m=module, i=inputs: m(*i), inputs)


# (rows a tile, static tile width, warps) to sweep for the convolution kernel.
CONVOLUTION_CONFIGS = (
    (16, 256, 4),
    (8, 256, 4),
    (16, 128, 4),
    (32, 256, 4),
    (32, 128, 4),
    (32, 64, 4),
    (64, 64, 4),
    (64, 128, 4),
    (64, 128, 8),
    (16, 256, 4),
    (128, 32, 4),
)


def _sweep(seq: int) -> None:
    """The convolution cases across launch configs."""
    print(f"sweep seq {seq}", flush=True)
    shipped = (convolution._BLOCK_L, convolution._BLOCK_C, convolution._NUM_WARPS)
    for config in CONVOLUTION_CONFIGS:
        convolution._BLOCK_L, convolution._BLOCK_C, convolution._NUM_WARPS = config
        for label, module, inputs in _cases(seq)[:3]:
            _report(label, str(config), lambda m=module, i=inputs: m(*i), inputs)
    convolution._BLOCK_L, convolution._BLOCK_C, convolution._NUM_WARPS = shipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seq", type=int, action="append")
    parser.add_argument("--sweep", action="store_true", help="sweep the convolution kernel's launch configs")
    args = parser.parse_args()
    apply_inkling2_patches()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    for seq in args.seq or (4096, 16384):
        (_sweep if args.sweep else _bench)(seq)


if __name__ == "__main__":
    main()
