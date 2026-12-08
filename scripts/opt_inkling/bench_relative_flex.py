"""Time ``inkling2_relative_flex`` at Inkling-2-Mini's attention shapes on one GPU, forward and forward+backward apart:
the shipped call, its kernel options swept, the same block mask without the relative-logits score_mod, and FA3's
causal and sliding kernels as the floor. Prints one line per variant with its effective TFLOP/s.

    python scripts/opt_inkling/bench_relative_flex.py --seq 4096 --seq 16384"""

from __future__ import annotations

import argparse

import torch
import triton

from halo.models.attention import inkling2_relative_flex as flex

HEADS, KV_HEADS, HEAD_DIM, EXTENT, WINDOW = 24, 8, 128, 1024, 1024
# Kernel options to sweep, beside the shipped ones (None keeps the module's).
OPTIONS = (
    None,
    {},
    {"BLOCK_M1": 64, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 64},
    {"BLOCK_M1": 32, "BLOCK_N1": 128, "BLOCK_M2": 128, "BLOCK_N2": 32},
    {"BLOCK_M": 128, "BLOCK_N": 128},
    {"BLOCK_M": 128, "BLOCK_N": 64, "num_warps": 8, "num_stages": 2},
    {"BLOCK_M": 64, "BLOCK_N": 64, "num_warps": 4, "num_stages": 3},
    {"USE_TMA": True},
    {"BACKEND": "FLASH"},
)


def _scores(seq: int, window: int | None) -> float:
    """Unmasked query-key pairs of one causal row."""
    if window is None:
        return seq * (seq + 1) / 2
    return sum(min(q + 1, window) for q in range(seq))


def _inputs(seq: int, requires_grad: bool):
    def randn(*shape):
        return (torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(requires_grad)

    query, key, value = (
        randn(1, HEADS, seq, HEAD_DIM),
        randn(1, KV_HEADS, seq, HEAD_DIM),
        randn(1, KV_HEADS, seq, HEAD_DIM),
    )
    bias = randn(1, seq, HEADS, EXTENT).transpose(1, 2)
    sinks = randn(1, HEADS, seq, 1)
    return query, key, value, bias, sinks


def _time(fn) -> float:
    return triton.testing.do_bench(fn, warmup=5, rep=40)


def _report(label: str, seq: int, window: int | None, forward, inputs) -> None:
    try:
        out = forward()
        fwd = _time(forward)
        grad = torch.randn_like(out)
        both = _time(lambda: torch.autograd.grad(forward(), [t for t in inputs if t.requires_grad], grad))
    except Exception as error:  # noqa: BLE001 - a variant the build refuses is reported and skipped
        print(f"  {label:58s} failed: {type(error).__name__}: {str(error).splitlines()[0][:120]}")
        return
    flops = 4 * _scores(seq, window) * HEADS * HEAD_DIM
    print(
        f"  {label:58s} fwd {fwd:8.3f} ms ({flops / fwd / 1e9:6.0f} TF/s)  fwd+bwd {both:8.3f} ms "
        f"({3.5 * flops / both / 1e9:6.0f} TF/s)"
    )


def _bench(seq: int, window: int | None) -> None:
    kind = "sliding" if window else "full"
    print(f"seq {seq} {kind}", flush=True)
    positions = torch.arange(seq, device="cuda").unsqueeze(0)
    query, key, value, bias, sinks = inputs = _inputs(seq, True)
    shipped = flex._KERNEL_OPTIONS
    for options in OPTIONS:
        flex._KERNEL_OPTIONS = shipped if options is None else options
        label = "shipped" if options is None else f"options {options}"
        _report(
            label,
            seq,
            window,
            lambda: flex.inkling2_relative_flex_attention(
                None,
                query,
                key,
                value,
                None,
                HEAD_DIM**-0.5,
                sliding_window=window,
                position_bias=bias,
                sinks=sinks,
                position_ids=positions,
            )[0],
            inputs,
        )
    flex._KERNEL_OPTIONS = shipped
    block_mask = flex._row_block_masks(positions, None, window, 1, seq)[0]
    _report(
        "block mask, no score_mod (shipped options)",
        seq,
        window,
        lambda: flex._compiled_flex(
            query,
            key,
            value,
            block_mask=block_mask,
            scale=HEAD_DIM**-0.5,
            enable_gqa=True,
            kernel_options=shipped,
        ),
        inputs[:3],
    )
    try:
        from flash_attn_interface import flash_attn_func  # noqa: PLC0415 - FA3 is in the Hopper image only
    except ImportError:
        print("  FA3: not importable")
        return
    q, k, v = (t.detach().transpose(1, 2).contiguous().requires_grad_() for t in (query, key, value))
    window_size = (-1, -1) if window is None else (window - 1, 0)

    def fa3():
        out = flash_attn_func(q, k, v, causal=True, window_size=window_size)
        return out[0] if isinstance(out, tuple) else out

    _report("FA3, no bias", seq, window, fa3, (q, k, v))


def main() -> None:
    # Every option set compiles its own graphs.
    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.accumulated_recompile_limit = 512
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seq", type=int, action="append")
    args = parser.parse_args()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    for seq in args.seq or (4096, 16384):
        for window in (None, WINDOW):
            _bench(seq, window)


if __name__ == "__main__":
    main()
