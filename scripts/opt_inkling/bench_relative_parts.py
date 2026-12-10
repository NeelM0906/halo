"""Time each launch of Inkling-2-Mini's relative attention apart on one GPU, at its full and sliding layers: the band
kernel and its two backward reads, the attention forward, and the backward's preprocess, ``zeros_like(dband)``,
key/value-gradient and query-gradient kernels. Each attention kernel also runs with its extent cut to one distance,
which skips nearly every band read and store, and FA3 runs the same causal or sliding shape as a floor. Prints one line
per piece with its time and effective TFLOP/s or GB/s.

    python scripts/opt_inkling/bench_relative_parts.py --seq 1024 --seq 4096 --seq 16384"""

from __future__ import annotations

import argparse

import torch
import triton

from halo.kernels import relative_attention as kernel
from halo.kernels import relative_band as band_kernel
from halo.models.attention import inkling2_relative_flex as flex

HEADS, KV_HEADS, HEAD_DIM, EXTENT, WINDOW, D_REL = 24, 8, 128, 1024, 1024, 16


def _pairs(seq: int, window: int | None) -> float:
    """Unmasked query-key pairs of one causal row, every head."""
    if window is None:
        return HEADS * seq * (seq + 1) / 2
    return HEADS * sum(min(q + 1, window) for q in range(seq))


def _inputs(seq: int, window: int | None):
    generator = torch.Generator(device="cuda").manual_seed(0)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=generator) * scale

    query = randn(1, seq, HEADS, HEAD_DIM).transpose(1, 2)
    key = randn(1, seq, KV_HEADS, HEAD_DIM).transpose(1, 2)
    value = randn(1, seq, KV_HEADS, HEAD_DIM).transpose(1, 2)
    states = randn(1, seq, HEADS, D_REL)
    projection = randn(D_REL, EXTENT, scale=0.25)
    band = band_kernel.relative_band(states, projection)
    sinks = randn(1, HEADS, seq, 1)
    first = flex._first_keys(torch.arange(seq, device="cuda").unsqueeze(0), window, 1, seq).contiguous()
    return query, key, value, states, projection, band, sinks, first


def _time(fn) -> float:
    return triton.testing.do_bench(fn, warmup=10, rep=50)


def _launch_forward(query, key, value, band, sinks, first, extent):
    """The forward kernel as ``_RelativeAttention.forward`` launches it, with ``extent`` as its EXTENT."""
    batch, heads, length, head_dim = query.shape
    layout = kernel.band_layout(EXTENT)
    out = torch.empty(batch, length, heads, head_dim, device=query.device, dtype=query.dtype)
    lse = torch.empty(batch, heads, length, device=query.device, dtype=torch.float32)
    config = kernel._CONFIGS.forward
    kernel._forward_kernel[(triton.cdiv(length, config.queries), batch * heads)](
        query, key, value, band, sinks, first, first, out, lse, length, HEAD_DIM**-0.5 * kernel._LOG2E,
        *query.stride()[:3], *key.stride()[:3], *value.stride()[:3], *band.stride()[:2], *sinks.stride()[:3],
        out.stride(0), out.stride(2), out.stride(1),
        HEADS=heads, GROUP=heads // key.shape[1], HEAD_DIM=head_dim, EXTENT=extent, ROW=layout.row,
        OFFSET=layout.offset, HAS_VALID=False, BAND_ALIGNED=kernel._band_aligned(band),
        BLOCK_Q=config.queries, BLOCK_K=config.keys, num_warps=config.warps, num_stages=config.stages,
    )  # fmt: skip
    return out, lse


class _Backward:
    """The backward's launches, each callable alone on one forward's saved tensors."""

    def __init__(self, query, key, value, band, sinks, first):
        self.query, self.key, self.value, self.band, self.sinks, self.first = query, key, value, band, sinks, first
        self.out, self.lse = _launch_forward(query, key, value, band, sinks, first, EXTENT)
        self.dout = torch.randn_like(self.out)
        self.delta = torch.empty_like(self.lse)
        self.dsinks = torch.empty_like(sinks)
        self.dq, self.dk, self.dv = torch.empty_like(query), torch.empty_like(key), torch.empty_like(value)
        self.dband = torch.zeros_like(band)
        self.bounds = kernel._query_bounds(first, kernel._CONFIGS.key_value_grads.keys)

    def _shared(self, extent):
        layout = kernel.band_layout(EXTENT)
        return {
            "GROUP": HEADS // KV_HEADS, "HEAD_DIM": HEAD_DIM, "EXTENT": extent, "ROW": layout.row,
            "OFFSET": layout.offset, "HAS_VALID": False, "BAND_ALIGNED": kernel._band_aligned(self.band),
        }  # fmt: skip

    def _strides(self):
        return (
            *self.query.stride()[:3], *self.key.stride()[:3], *self.value.stride()[:3], *self.band.stride()[:2],
            self.out.stride(0), self.out.stride(2), self.out.stride(1),
        )  # fmt: skip

    def preprocess(self):
        length = self.query.shape[2]
        config = kernel._CONFIGS.query_grads
        kernel._preprocess_kernel[(triton.cdiv(length, config.queries), HEADS)](
            self.out, self.dout, self.lse, self.sinks, self.delta, self.dsinks, length,
            self.out.stride(0), self.out.stride(2), self.out.stride(1), *self.sinks.stride()[:3],
            HEADS=HEADS, HEAD_DIM=HEAD_DIM, BLOCK_Q=config.queries, num_warps=4,
        )  # fmt: skip

    def zeros(self):
        return torch.zeros_like(self.band)

    def key_value_grads(self, extent=EXTENT):
        config = kernel._CONFIGS.key_value_grads
        kernel._key_value_grads_kernel[(self.bounds.shape[1] // 2, KV_HEADS)](
            self.query, self.key, self.value, self.band, self.first, self.first, self.bounds, self.dout, self.lse,
            self.delta, self.dk, self.dv, self.dband, self.query.shape[2], HEAD_DIM**-0.5 * kernel._LOG2E,
            *self._strides(), KV_HEADS=KV_HEADS, BLOCK_Q=config.queries, BLOCK_K=config.keys, **self._shared(extent),
            num_warps=config.warps, num_stages=config.stages,
        )  # fmt: skip

    def query_grads(self, extent=EXTENT):
        length = self.query.shape[2]
        config = kernel._CONFIGS.query_grads
        kernel._query_grads_kernel[(triton.cdiv(length, config.queries), HEADS)](
            self.query, self.key, self.value, self.band, self.first, self.first, self.dout, self.lse, self.delta,
            self.dq, length, HEAD_DIM**-0.5 * kernel._LOG2E, *self._strides(),
            HEADS=HEADS, BLOCK_Q=config.queries, BLOCK_K=config.keys, **self._shared(extent),
            num_warps=config.warps, num_stages=config.stages,
        )  # fmt: skip


def _fa3():
    try:
        from flash_attn_interface import flash_attn_func  # noqa: PLC0415 - FA3 ships in the Hopper image only
    except ImportError:
        return None
    return flash_attn_func


def _report(seq, kind, label, ms, flops=None, bytes_moved=None):
    rate = ""
    if flops:
        rate = f"{flops / ms / 1e9:7.0f} TF/s"
    elif bytes_moved:
        rate = f"{bytes_moved / ms / 1e6:7.0f} GB/s"
    print(f"seq {seq:>6} {kind:<7} {label:<34} {ms:8.3f} ms  {rate}", flush=True)


def _bench(seq: int, window: int | None) -> None:
    kind = "sliding" if window else "full"
    query, key, value, states, projection, band, sinks, first = _inputs(seq, window)
    pairs = _pairs(seq, window)
    fwd_flops, bwd_flops = 4 * pairs * HEAD_DIM, 10 * pairs * HEAD_DIM
    band_bytes = band.numel() * band.element_size()
    extent_bytes = HEADS * seq * EXTENT * band.element_size()
    with torch.no_grad():
        _report(seq, kind, "band forward", _time(lambda: band_kernel.relative_band(states, projection)),
                bytes_moved=band_bytes)  # fmt: skip
    grad_band = torch.randn_like(band)
    grad_states = torch.empty_like(states)
    constants = band_kernel._launch_constants(HEADS, D_REL, EXTENT)

    def states_grad():
        band_kernel._states_grad_kernel[(triton.cdiv(seq, band_kernel._BLOCK_Q), HEADS)](
            grad_band, projection, grad_states, seq, *grad_states.stride()[:3], projection.stride(0),
            *grad_band.stride()[:2], **constants, num_warps=band_kernel._NUM_WARPS,
        )  # fmt: skip

    layout = kernel.band_layout(EXTENT)
    columns = grad_band[..., layout.offset - EXTENT + 1 : layout.offset + 1]
    _report(seq, kind, "band backward: states grad", _time(states_grad), bytes_moved=extent_bytes)
    _report(seq, kind, "band backward: projection grad",
            _time(lambda: torch.einsum("blhr,bhlc->rc", states, columns).flip(-1)), bytes_moved=extent_bytes)  # fmt: skip
    _report(seq, kind, "attention forward",
            _time(lambda: _launch_forward(query, key, value, band, sinks, first, EXTENT)), flops=fwd_flops)  # fmt: skip
    _report(seq, kind, "attention forward, extent 1",
            _time(lambda: _launch_forward(query, key, value, band, sinks, first, 1)), flops=fwd_flops)  # fmt: skip
    backward = _Backward(query, key, value, band, sinks, first)
    _report(seq, kind, "backward: preprocess", _time(backward.preprocess))
    _report(seq, kind, "backward: zeros_like(dband)", _time(backward.zeros), bytes_moved=band_bytes)
    kv_flops, q_flops = 8 * pairs * HEAD_DIM, 6 * pairs * HEAD_DIM
    _report(seq, kind, "backward: key/value grads", _time(backward.key_value_grads), flops=kv_flops)
    _report(seq, kind, "backward: key/value grads, extent 1",
            _time(lambda: backward.key_value_grads(1)), flops=kv_flops)  # fmt: skip
    _report(seq, kind, "backward: query grads", _time(backward.query_grads), flops=q_flops)
    _report(seq, kind, "backward: query grads, extent 1", _time(lambda: backward.query_grads(1)), flops=q_flops)
    fa3 = _fa3()
    if fa3 is None:
        print(f"seq {seq:>6} {kind:<7} FA3 not importable", flush=True)
        return
    q, k, v = (t.transpose(1, 2).contiguous().requires_grad_() for t in (query, key, value))
    window_size = (-1, -1) if window is None else (window - 1, 0)

    def fa3_forward():
        return fa3(q, k, v, causal=True, window_size=window_size)

    with torch.no_grad():
        _report(seq, kind, "FA3 forward", _time(fa3_forward), flops=fwd_flops)
    out = fa3_forward()
    out = out[0] if isinstance(out, tuple) else out
    dout = torch.randn_like(out)
    _report(seq, kind, "FA3 backward",
            _time(lambda: torch.autograd.grad(out, (q, k, v), dout, retain_graph=True)), flops=bwd_flops)  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seq", type=int, action="append")
    args = parser.parse_args()
    print(torch.__version__, triton.__version__, torch.cuda.get_device_name(), flush=True)
    for seq in args.seq or (1024, 4096, 16384):
        for window in (None, WINDOW):
            _bench(seq, window)


if __name__ == "__main__":
    main()
