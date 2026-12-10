"""Causal attention with a query-conditioned relative-logits bias and a per-query sink, in Triton, CUDA only: Inkling 2's
attention. Each query ``q`` reaches the keys from ``first[q]`` (its document start or sliding-window edge) to itself,
and adds ``bias[q, q - k] = states[q] @ projection[:, q - k]`` to key ``k``'s score under the extent, none past it.
The bias is built into a band in which one tile's entries form a strided rectangle, so the forward loads it beside a
key tile and the backward stores its gradient in place, with no atomics: both directions are deterministic."""

from __future__ import annotations

import functools
import itertools
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from halo.kernels.relative_band import (
    MAX_TILE_SPAN,
    SUPPORTED_DTYPES,
    band_layout,
    build_relative_band,
    relative_band_backward,
)

_LOG2E = 1.4426950408889634
# Lengths and the strides that scale with them change per call, and the sinks' strides with the layout a caller hands
# over; specialized, each divisibility class would compile a binary of its own mid-run.
_RUNTIME_ARGUMENTS = [
    "length",
    "stride_qb",
    "stride_kb",
    "stride_vb",
    "stride_bb",
    "stride_bh",
    "stride_sb",
    "stride_sh",
    "stride_sl",
    "stride_ob",
    "stride_dqb",
    "stride_dkb",
    "stride_dvb",
]


class LaunchConfig(NamedTuple):
    queries: int
    keys: int
    warps: int
    stages: int


class KernelConfigs(NamedTuple):
    forward: LaunchConfig
    key_value_grads: LaunchConfig
    query_grads: LaunchConfig


_CONFIGS = KernelConfigs(
    forward=LaunchConfig(queries=128, keys=64, warps=8, stages=3),
    key_value_grads=LaunchConfig(queries=32, keys=64, warps=4, stages=2),
    query_grads=LaunchConfig(queries=128, keys=64, warps=8, stages=3),
)
# A key/value-gradient grid of fewer programs than this many per SM splits each group into one program per query head.
# At one wave a 1,024-token row splits; a 2,048-token sliding layer runs slower split.
_KEY_VALUE_SPLIT_WAVES = 1


@triton.jit
def _band_base(batch, head, stride_bb, stride_bh, OFFSET: tl.constexpr, ALIGNED: tl.constexpr):
    """Where one head's band starts, past its offset; ``ALIGNED`` when both strides are multiples of 16, so a tile's
    rows load as 16-byte vectors."""
    base = batch * stride_bb + head * stride_bh
    if ALIGNED:
        base = tl.multiple_of(base, 16)
    return base + OFFSET


@triton.jit
def _tile_scores(
    q,
    k,
    BAND,
    band_base,
    VALID,
    valid_base,
    rows,
    cols,
    row_ok,
    first,
    length,
    scale_log2,
    ROW: tl.constexpr,
    BIAS: tl.constexpr,
    MASK: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    """One tile's log2-domain scores, masked keys at -inf. A tile the caller knows lies past every row's first key and
    below the diagonal skips the mask; one wholly past the extent skips the band."""
    s = tl.dot(q, tl.trans(k)) * scale_log2
    if BIAS:
        bias = tl.load(BAND + band_base + rows[:, None] * (ROW - 1) + cols[None, :], mask=row_ok[:, None], other=0.0)
        s += bias.to(tl.float32) * 1.4426950408889634
    if MASK:
        s = tl.where((cols[None, :] <= rows[:, None]) & (cols[None, :] >= first[:, None]), s, float("-inf"))
    if HAS_VALID:
        valid_cols = tl.load(VALID + valid_base + cols, mask=cols < length, other=0)
        s = tl.where(valid_cols[None, :] > 0, s, float("-inf"))
    return s


@triton.jit
def _key_spans(FIRST, first_base, q0, length, EXTENT: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr):
    """The key-tile bounds of one query tile, ascending: its first reachable tile, the end of the tiles some row's
    first key cuts, the first tile within the extent of the tile's first row, the diagonal tile and the end."""
    k_low = tl.load(FIRST + first_base + q0) // BLOCK_K * BLOCK_K
    first_high = tl.load(FIRST + first_base + tl.minimum(q0 + BLOCK_Q, length) - 1)
    diagonal = q0 // BLOCK_K * BLOCK_K
    cut = tl.minimum(tl.cdiv(first_high, BLOCK_K) * BLOCK_K, diagonal)
    near = tl.minimum(tl.maximum(tl.maximum(q0 - EXTENT + 1, 0) // BLOCK_K * BLOCK_K, k_low), diagonal)
    return k_low, cut, near, diagonal, tl.minimum(q0 + BLOCK_Q, length)


@triton.jit
def _forward_span(
    acc,
    l_i,
    m_i,
    q,
    k_base,
    v_base,
    BAND,
    band_base,
    VALID,
    valid_base,
    rows,
    row_ok,
    first,
    dims,
    k_from,
    k_to,
    length,
    scale_log2,
    stride_kl,
    stride_vl,
    ROW: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BIAS: tl.constexpr,
    MASK: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    for k0 in range(k_from, k_to, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        if MASK:
            k = tl.load(k_base + cols[:, None] * stride_kl + dims[None, :], mask=cols[:, None] < length, other=0.0)
            v = tl.load(v_base + cols[:, None] * stride_vl + dims[None, :], mask=cols[:, None] < length, other=0.0)
        else:
            k = tl.load(k_base + cols[:, None] * stride_kl + dims[None, :])
            v = tl.load(v_base + cols[:, None] * stride_vl + dims[None, :])
        s = _tile_scores(
            q, k, BAND, band_base, VALID, valid_base, rows, cols, row_ok, first, length, scale_log2,
            ROW, BIAS, MASK, HAS_VALID,
        )  # fmt: skip
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    return acc, l_i, m_i


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _forward_kernel(
    Q,
    K,
    V,
    BAND,
    SINKS,
    FIRST,
    VALID,
    OUT,
    LSE,
    length,
    scale_log2,
    stride_qb,
    stride_qh,
    stride_ql,
    stride_kb,
    stride_kh,
    stride_kl,
    stride_vb,
    stride_vh,
    stride_vl,
    stride_bb,
    stride_bh,
    stride_sb,
    stride_sh,
    stride_sl,
    stride_ob,
    stride_oh,
    stride_ol,
    HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EXTENT: tl.constexpr,
    ROW: tl.constexpr,
    OFFSET: tl.constexpr,
    HAS_VALID: tl.constexpr,
    BAND_ALIGNED: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # The longest query tiles launch first.
    q0 = (tl.num_programs(0) - 1 - tl.program_id(0)) * BLOCK_Q
    batch = tl.program_id(1) // HEADS
    head = tl.program_id(1) % HEADS
    rows = q0 + tl.arange(0, BLOCK_Q)
    dims = tl.arange(0, HEAD_DIM)
    row_ok = rows < length
    q = tl.load(
        Q + tl.multiple_of(batch * stride_qb + head * stride_qh, 8) + rows[:, None] * stride_ql + dims[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )
    first_base = batch * length
    first = tl.load(FIRST + first_base + rows, mask=row_ok, other=length)
    sink = tl.load(SINKS + batch * stride_sb + head * stride_sh + rows * stride_sl, mask=row_ok, other=0.0)
    # The sink is a key of value zero: it starts the running max and adds exp(sink - max) to the normalizer.
    m_i = sink.to(tl.float32) * 1.4426950408889634
    l_i = tl.full([BLOCK_Q], 1.0, tl.float32)
    acc = tl.zeros([BLOCK_Q, HEAD_DIM], tl.float32)
    k_base = K + tl.multiple_of(batch * stride_kb + (head // GROUP) * stride_kh, 8)
    v_base = V + tl.multiple_of(batch * stride_vb + (head // GROUP) * stride_vh, 8)
    band_base = _band_base(batch, head, stride_bb, stride_bh, OFFSET, BAND_ALIGNED)
    k_low, cut, near, diagonal, k_end = _key_spans(FIRST, first_base, q0, length, EXTENT, BLOCK_Q, BLOCK_K)
    acc, l_i, m_i = _forward_span(
        acc, l_i, m_i, q, k_base, v_base, BAND, band_base, VALID, first_base, rows, row_ok, first, dims, k_low,
        tl.minimum(cut, near), length, scale_log2, stride_kl, stride_vl, ROW, BLOCK_K, False, True, HAS_VALID,
    )  # fmt: skip
    acc, l_i, m_i = _forward_span(
        acc, l_i, m_i, q, k_base, v_base, BAND, band_base, VALID, first_base, rows, row_ok, first, dims, cut, near,
        length, scale_log2, stride_kl, stride_vl, ROW, BLOCK_K, False, False, HAS_VALID,
    )  # fmt: skip
    acc, l_i, m_i = _forward_span(
        acc, l_i, m_i, q, k_base, v_base, BAND, band_base, VALID, first_base, rows, row_ok, first, dims, near, cut,
        length, scale_log2, stride_kl, stride_vl, ROW, BLOCK_K, True, True, HAS_VALID,
    )  # fmt: skip
    acc, l_i, m_i = _forward_span(
        acc, l_i, m_i, q, k_base, v_base, BAND, band_base, VALID, first_base, rows, row_ok, first, dims,
        tl.maximum(cut, near), diagonal, length, scale_log2, stride_kl, stride_vl, ROW, BLOCK_K, True, False,
        HAS_VALID,
    )  # fmt: skip
    acc, l_i, m_i = _forward_span(
        acc, l_i, m_i, q, k_base, v_base, BAND, band_base, VALID, first_base, rows, row_ok, first, dims, diagonal,
        k_end, length, scale_log2, stride_kl, stride_vl, ROW, BLOCK_K, True, True, HAS_VALID,
    )  # fmt: skip
    out = acc / l_i[:, None]
    tl.store(
        OUT + tl.multiple_of(batch * stride_ob + head * stride_oh, 8) + rows[:, None] * stride_ol + dims[None, :],
        out.to(OUT.dtype.element_ty),
        mask=row_ok[:, None],
    )
    lse = (m_i + tl.math.log2(l_i)) * 0.6931471805599453
    tl.store(LSE + (batch * HEADS + head) * length + rows, lse, mask=row_ok)


@triton.jit(do_not_specialize=["length", "stride_ob", "stride_sb", "stride_sh", "stride_sl"])
def _preprocess_kernel(
    OUT,
    DOUT,
    LSE,
    SINKS,
    DELTA,
    DSINKS,
    length,
    stride_ob,
    stride_oh,
    stride_ol,
    stride_sb,
    stride_sh,
    stride_sl,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    """``delta = rowsum(dout * out)`` and the sink's gradient, ``-exp(sink - lse) * delta``."""
    batch = tl.program_id(1) // HEADS
    head = tl.program_id(1) % HEADS
    rows = tl.program_id(0) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    dims = tl.arange(0, HEAD_DIM)
    row_ok = rows < length
    offsets = tl.multiple_of(batch * stride_ob + head * stride_oh, 8) + rows[:, None] * stride_ol + dims[None, :]
    out = tl.load(OUT + offsets, mask=row_ok[:, None]).to(tl.float32)
    dout = tl.load(DOUT + offsets, mask=row_ok[:, None]).to(tl.float32)
    delta = tl.sum(out * dout, 1)
    stats = (batch * HEADS + head) * length + rows
    tl.store(DELTA + stats, delta, mask=row_ok)
    lse = tl.load(LSE + stats, mask=row_ok, other=0.0)
    sink_offsets = batch * stride_sb + head * stride_sh + rows * stride_sl
    sink = tl.load(SINKS + sink_offsets, mask=row_ok, other=0.0).to(tl.float32)
    tl.store(DSINKS + sink_offsets, (-tl.exp(sink - lse) * delta).to(DSINKS.dtype.element_ty), mask=row_ok)


@triton.jit
def _key_value_span(
    dk,
    dv,
    k,
    v,
    q_base,
    DOUT,
    o_base,
    LSE,
    DELTA,
    stats_base,
    BAND,
    DBAND,
    band_base,
    FIRST,
    VALID,
    first_base,
    cols,
    dims,
    q_from,
    q_to,
    length,
    scale_log2,
    stride_ql,
    stride_ol,
    ROW: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BIAS: tl.constexpr,
    MASK: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    """Keys along the rows of every tile: the scores come out transposed from ``k @ q^T``, so the probabilities and
    score gradients feed the dV and dK products as they are, with no transpose in registers."""
    if HAS_VALID:
        valid_cols = tl.load(VALID + first_base + cols, mask=cols < length, other=0)
    for q0 in range(q_from, q_to, BLOCK_Q):
        rows = q0 + tl.arange(0, BLOCK_Q)
        row_ok = rows < length
        q_t = tl.load(q_base + rows[None, :] * stride_ql + dims[:, None], mask=row_ok[None, :], other=0.0)
        dout = tl.load(DOUT + o_base + rows[:, None] * stride_ol + dims[None, :], mask=row_ok[:, None], other=0.0)
        # A row past the end takes an infinite normalizer: its probabilities are zero.
        lse2 = tl.load(LSE + stats_base + rows, mask=row_ok, other=float("inf")) * 1.4426950408889634
        delta = tl.load(DELTA + stats_base + rows, mask=row_ok, other=0.0)
        s_t = tl.dot(k, q_t) * scale_log2
        if BIAS:
            band_t = band_base + rows[None, :] * (ROW - 1) + cols[:, None]
            s_t += tl.load(BAND + band_t, mask=row_ok[None, :], other=0.0).to(tl.float32) * 1.4426950408889634
        if MASK:
            first = tl.load(FIRST + first_base + rows, mask=row_ok, other=length)
            s_t = tl.where((cols[:, None] <= rows[None, :]) & (cols[:, None] >= first[None, :]), s_t, float("-inf"))
        if HAS_VALID:
            s_t = tl.where(valid_cols[:, None] > 0, s_t, float("-inf"))
        p_t = tl.math.exp2(s_t - lse2[None, :])
        dv += tl.dot(p_t.to(dout.dtype), dout)
        ds_t = p_t * (tl.dot(v, tl.trans(dout)) - delta[None, :])
        dk += tl.dot(ds_t.to(q_t.dtype), tl.trans(q_t))
        if BIAS:
            tl.store(DBAND + band_t, ds_t.to(DBAND.dtype.element_ty), mask=row_ok[None, :])
    return dk, dv


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _key_value_grads_kernel(
    Q,
    K,
    V,
    BAND,
    FIRST,
    VALID,
    QUERY_BOUNDS,
    DOUT,
    LSE,
    DELTA,
    DK,
    DV,
    DBAND,
    length,
    scale_log2,
    stride_qb,
    stride_qh,
    stride_ql,
    stride_kb,
    stride_kh,
    stride_kl,
    stride_vb,
    stride_vh,
    stride_vl,
    stride_bb,
    stride_bh,
    stride_ob,
    stride_oh,
    stride_ol,
    stride_dkb,
    stride_dkh,
    stride_dkl,
    stride_dvb,
    stride_dvh,
    stride_dvl,
    KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    MEMBERS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EXTENT: tl.constexpr,
    ROW: tl.constexpr,
    OFFSET: tl.constexpr,
    HAS_VALID: tl.constexpr,
    BAND_ALIGNED: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One key tile of one key/value head over ``MEMBERS`` of its group's query heads: their share of dK and dV, stored
    in output slot ``kv_head * GROUP // MEMBERS + part``, and the band's gradient, the score gradient of each (query,
    key) pair it holds, stored where the forward read the bias."""
    # The first key tiles, which the most queries reach, launch first.
    tile = tl.program_id(0)
    batch = tl.program_id(1) // (KV_HEADS * (GROUP // MEMBERS))
    slot = tl.program_id(1) % (KV_HEADS * (GROUP // MEMBERS))
    kv_head = slot // (GROUP // MEMBERS)
    k0 = tile * BLOCK_K
    cols = k0 + tl.arange(0, BLOCK_K)
    dims = tl.arange(0, HEAD_DIM)
    col_ok = cols < length
    k = tl.load(
        K + tl.multiple_of(batch * stride_kb + kv_head * stride_kh, 8) + cols[:, None] * stride_kl + dims[None, :],
        mask=col_ok[:, None],
        other=0.0,
    )
    v = tl.load(
        V + tl.multiple_of(batch * stride_vb + kv_head * stride_vh, 8) + cols[:, None] * stride_vl + dims[None, :],
        mask=col_ok[:, None],
        other=0.0,
    )
    dk = tl.zeros([BLOCK_K, HEAD_DIM], tl.float32)
    dv = tl.zeros([BLOCK_K, HEAD_DIM], tl.float32)
    # Query-tile bounds, ascending: the diagonal tiles end where every row lies past the key tile, the band ends where
    # the first row lies past the extent, and from the cut on some row's first key lies past the tile's start.
    bounds = QUERY_BOUNDS + batch * 2 * tl.num_programs(0)
    q_end = tl.load(bounds + tl.num_programs(0) + tile)
    q_start = tl.minimum(k0 // BLOCK_Q * BLOCK_Q, q_end)
    diagonal_end = tl.minimum(tl.cdiv(k0 + BLOCK_K - 1, BLOCK_Q) * BLOCK_Q, q_end)
    near_end = tl.minimum(tl.maximum(tl.cdiv(k0 + BLOCK_K - 1 + EXTENT, BLOCK_Q) * BLOCK_Q, diagonal_end), q_end)
    cut = tl.minimum(tl.maximum(tl.load(bounds + tile) // BLOCK_Q * BLOCK_Q, diagonal_end), q_end)
    first_base = batch * length
    for member in range(MEMBERS):
        head = slot * MEMBERS + member
        stats_base = (batch * KV_HEADS * GROUP + head) * length
        q_base = Q + tl.multiple_of(batch * stride_qb + head * stride_qh, 8)
        o_base = tl.multiple_of(batch * stride_ob + head * stride_oh, 8)
        band_base = _band_base(batch, head, stride_bb, stride_bh, OFFSET, BAND_ALIGNED)
        dk, dv = _key_value_span(
            dk, dv, k, v, q_base, DOUT, o_base, LSE, DELTA, stats_base, BAND, DBAND, band_base, FIRST, VALID,
            first_base, cols, dims, q_start, diagonal_end, length, scale_log2, stride_ql, stride_ol, ROW, BLOCK_Q,
            True, True, HAS_VALID,
        )  # fmt: skip
        dk, dv = _key_value_span(
            dk, dv, k, v, q_base, DOUT, o_base, LSE, DELTA, stats_base, BAND, DBAND, band_base, FIRST, VALID,
            first_base, cols, dims, diagonal_end, tl.minimum(near_end, cut), length, scale_log2, stride_ql, stride_ol,
            ROW, BLOCK_Q, True, False, HAS_VALID,
        )  # fmt: skip
        dk, dv = _key_value_span(
            dk, dv, k, v, q_base, DOUT, o_base, LSE, DELTA, stats_base, BAND, DBAND, band_base, FIRST, VALID,
            first_base, cols, dims, near_end, cut, length, scale_log2, stride_ql, stride_ol, ROW, BLOCK_Q, False,
            False, HAS_VALID,
        )  # fmt: skip
        dk, dv = _key_value_span(
            dk, dv, k, v, q_base, DOUT, o_base, LSE, DELTA, stats_base, BAND, DBAND, band_base, FIRST, VALID,
            first_base, cols, dims, cut, near_end, length, scale_log2, stride_ql, stride_ol, ROW, BLOCK_Q, True, True,
            HAS_VALID,
        )  # fmt: skip
        dk, dv = _key_value_span(
            dk, dv, k, v, q_base, DOUT, o_base, LSE, DELTA, stats_base, BAND, DBAND, band_base, FIRST, VALID,
            first_base, cols, dims, tl.maximum(near_end, cut), q_end, length, scale_log2, stride_ql, stride_ol, ROW,
            BLOCK_Q, False, True, HAS_VALID,
        )  # fmt: skip
    scale = scale_log2 * 0.6931471805599453
    offsets = tl.multiple_of(batch * stride_dkb + slot * stride_dkh, 8) + cols[:, None] * stride_dkl + dims[None, :]
    tl.store(DK + offsets, (dk * scale).to(DK.dtype.element_ty), mask=col_ok[:, None])
    offsets = tl.multiple_of(batch * stride_dvb + slot * stride_dvh, 8) + cols[:, None] * stride_dvl + dims[None, :]
    tl.store(DV + offsets, dv.to(DV.dtype.element_ty), mask=col_ok[:, None])


@triton.jit
def _query_span(
    dq,
    q,
    dout,
    lse2,
    delta,
    k_base,
    v_base,
    BAND,
    band_base,
    VALID,
    valid_base,
    rows,
    row_ok,
    first,
    dims,
    k_from,
    k_to,
    length,
    scale_log2,
    stride_kl,
    stride_vl,
    ROW: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BIAS: tl.constexpr,
    MASK: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    for k0 in range(k_from, k_to, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        if MASK:
            k = tl.load(k_base + cols[:, None] * stride_kl + dims[None, :], mask=cols[:, None] < length, other=0.0)
            v = tl.load(v_base + cols[:, None] * stride_vl + dims[None, :], mask=cols[:, None] < length, other=0.0)
        else:
            k = tl.load(k_base + cols[:, None] * stride_kl + dims[None, :])
            v = tl.load(v_base + cols[:, None] * stride_vl + dims[None, :])
        s = _tile_scores(
            q, k, BAND, band_base, VALID, valid_base, rows, cols, row_ok, first, length, scale_log2,
            ROW, BIAS, MASK, HAS_VALID,
        )  # fmt: skip
        p = tl.math.exp2(s - lse2[:, None])
        ds = p * (tl.dot(dout, tl.trans(v)) - delta[:, None])
        dq += tl.dot(ds.to(k.dtype), k)
    return dq


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _query_grads_kernel(
    Q,
    K,
    V,
    BAND,
    FIRST,
    VALID,
    DOUT,
    LSE,
    DELTA,
    DQ,
    length,
    scale_log2,
    stride_qb,
    stride_qh,
    stride_ql,
    stride_kb,
    stride_kh,
    stride_kl,
    stride_vb,
    stride_vh,
    stride_vl,
    stride_bb,
    stride_bh,
    stride_ob,
    stride_oh,
    stride_ol,
    stride_dqb,
    stride_dqh,
    stride_dql,
    HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EXTENT: tl.constexpr,
    ROW: tl.constexpr,
    OFFSET: tl.constexpr,
    HAS_VALID: tl.constexpr,
    BAND_ALIGNED: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    q0 = (tl.num_programs(0) - 1 - tl.program_id(0)) * BLOCK_Q
    batch = tl.program_id(1) // HEADS
    head = tl.program_id(1) % HEADS
    rows = q0 + tl.arange(0, BLOCK_Q)
    dims = tl.arange(0, HEAD_DIM)
    row_ok = rows < length
    q_offsets = tl.multiple_of(batch * stride_qb + head * stride_qh, 8) + rows[:, None] * stride_ql + dims[None, :]
    q = tl.load(Q + q_offsets, mask=row_ok[:, None], other=0.0)
    dout = tl.load(
        DOUT + tl.multiple_of(batch * stride_ob + head * stride_oh, 8) + rows[:, None] * stride_ol + dims[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )
    first_base = batch * length
    first = tl.load(FIRST + first_base + rows, mask=row_ok, other=length)
    stats = (batch * HEADS + head) * length + rows
    lse2 = tl.load(LSE + stats, mask=row_ok, other=float("inf")) * 1.4426950408889634
    delta = tl.load(DELTA + stats, mask=row_ok, other=0.0)
    dq = tl.zeros([BLOCK_Q, HEAD_DIM], tl.float32)
    k_base = K + tl.multiple_of(batch * stride_kb + (head // GROUP) * stride_kh, 8)
    v_base = V + tl.multiple_of(batch * stride_vb + (head // GROUP) * stride_vh, 8)
    band_base = _band_base(batch, head, stride_bb, stride_bh, OFFSET, BAND_ALIGNED)
    k_low, cut, near, diagonal, k_end = _key_spans(FIRST, first_base, q0, length, EXTENT, BLOCK_Q, BLOCK_K)
    dq = _query_span(
        dq, q, dout, lse2, delta, k_base, v_base, BAND, band_base, VALID, first_base, rows, row_ok, first, dims,
        k_low, tl.minimum(cut, near), length, scale_log2, stride_kl, stride_vl, ROW, BLOCK_K, False, True, HAS_VALID,
    )  # fmt: skip
    dq = _query_span(
        dq, q, dout, lse2, delta, k_base, v_base, BAND, band_base, VALID, first_base, rows, row_ok, first, dims, cut,
        near, length, scale_log2, stride_kl, stride_vl, ROW, BLOCK_K, False, False, HAS_VALID,
    )  # fmt: skip
    dq = _query_span(
        dq, q, dout, lse2, delta, k_base, v_base, BAND, band_base, VALID, first_base, rows, row_ok, first, dims, near,
        cut, length, scale_log2, stride_kl, stride_vl, ROW, BLOCK_K, True, True, HAS_VALID,
    )  # fmt: skip
    dq = _query_span(
        dq, q, dout, lse2, delta, k_base, v_base, BAND, band_base, VALID, first_base, rows, row_ok, first, dims,
        tl.maximum(cut, near), diagonal, length, scale_log2, stride_kl, stride_vl, ROW, BLOCK_K, True, False,
        HAS_VALID,
    )  # fmt: skip
    dq = _query_span(
        dq, q, dout, lse2, delta, k_base, v_base, BAND, band_base, VALID, first_base, rows, row_ok, first, dims,
        diagonal, k_end, length, scale_log2, stride_kl, stride_vl, ROW, BLOCK_K, True, True, HAS_VALID,
    )  # fmt: skip
    dq_offsets = tl.multiple_of(batch * stride_dqb + head * stride_dqh, 8) + rows[:, None] * stride_dql + dims[None, :]
    tl.store(DQ + dq_offsets, (dq * scale_log2 * 0.6931471805599453).to(DQ.dtype.element_ty), mask=row_ok[:, None])


def _require_inputs(query, key, value, states, projection, sinks, first, valid) -> None:
    batch, heads, length, head_dim = query.shape
    if not query.is_cuda or query.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"relative_attention runs on CUDA in {SUPPORTED_DTYPES}, got {query.dtype} on {query.device}")
    if head_dim not in (16, 32, 64, 128) or heads % key.shape[1] or key.shape != value.shape:
        raise ValueError(
            f"relative_attention takes head_dim 16, 32, 64 or 128 and key/value heads dividing the query heads, got query "
            f"{tuple(query.shape)}, key {tuple(key.shape)}, value {tuple(value.shape)}"
        )
    if any(t.stride(-1) != 1 or any(stride % 8 for stride in t.stride()[:3]) for t in (query, key, value)):
        raise ValueError(
            "relative_attention reads query, key and value with a unit stride along head_dim and the other strides "
            f"multiples of 8, got {query.stride()}, {key.stride()}, {value.stride()}"
        )
    if states.shape[:3] != (batch, length, heads) or (states.dtype, projection.dtype) != (query.dtype, query.dtype):
        raise ValueError(
            f"relative_attention takes {query.dtype} relative states [{batch}, {length}, {heads}, d_rel] and a "
            f"projection [d_rel, extent], got {states.dtype} {tuple(states.shape)} and {projection.dtype} "
            f"{tuple(projection.shape)}"
        )
    if sinks.shape != (batch, heads, length, 1):
        raise ValueError(
            f"relative_attention takes sinks of shape {(batch, heads, length, 1)}, got {tuple(sinks.shape)}"
        )
    for name, tensor in (("first", first), ("valid", valid)):
        if tensor is not None and (
            tensor.dtype != torch.int32 or tensor.shape != (batch, length) or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"relative_attention takes {name} as contiguous int32 [batch, length], got {tensor.dtype} {tuple(tensor.shape)}"
            )


def _query_bounds(first: torch.Tensor, block_keys: int) -> torch.Tensor:
    """Per key tile, ``[batch, 2 * tiles]``: the first query whose first key lies past the tile's start, then one past
    the last query that reaches into the tile. ``first`` ascends along each row."""
    length = first.shape[-1]
    starts = torch.arange(0, length, block_keys, device=first.device, dtype=torch.int32)
    lasts = (starts + block_keys - 1).clamp_(max=length - 1)
    keys = torch.cat([starts, lasts]).expand(first.shape[0], -1).contiguous()
    return torch.searchsorted(first, keys, right=True, out_int32=True)


@functools.cache
def _multiprocessors(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _key_value_members(batch: int, kv_heads: int, group: int, tiles: int, device: torch.device) -> int:
    """Query heads one key/value-gradient program covers: its whole group, or one when a program per group would leave
    the SMs underfilled. Split, each head's dK and dV go to an fp32 partial that the group then sums."""
    if batch * kv_heads * tiles >= _KEY_VALUE_SPLIT_WAVES * _multiprocessors(device):
        return group
    return 1


def _backward_launch(query, key, value, band, out, extent, has_valid) -> tuple[tuple[int, ...], dict[str, int]]:
    """The input strides and constants both gradient kernels take."""
    layout = band_layout(extent)
    strides = (
        *query.stride()[:3], *key.stride()[:3], *value.stride()[:3], *band.stride()[:2],
        out.stride(0), out.stride(2), out.stride(1),
    )  # fmt: skip
    constants = {
        "GROUP": query.shape[1] // key.shape[1], "HEAD_DIM": query.shape[3], "EXTENT": extent, "ROW": layout.row,
        "OFFSET": layout.offset, "HAS_VALID": has_valid, "BAND_ALIGNED": _band_aligned(band),
    }  # fmt: skip
    return strides, constants


def _key_value_grads(query, key, value, band, first, valid, dout, out, lse, delta, dband, scale, extent):
    """dK and dV, and every reached pair's score gradient stored in ``dband``."""
    batch, heads, length, head_dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    config = _CONFIGS.key_value_grads
    bounds = _query_bounds(first, config.keys)
    tiles = bounds.shape[1] // 2
    members = _key_value_members(batch, kv_heads, group, tiles, query.device)
    dkey, dvalue = torch.empty_like(key), torch.empty_like(value)
    if members == group:
        grad_key, grad_value = dkey, dvalue
    else:
        grad_key, grad_value = (
            torch.empty(batch, heads, length, head_dim, device=query.device, dtype=torch.float32) for _ in range(2)
        )
    strides, constants = _backward_launch(query, key, value, band, out, extent, valid is not None)
    _key_value_grads_kernel[(tiles, batch * kv_heads * (group // members))](
        query, key, value, band, first, first if valid is None else valid, bounds, dout, lse, delta, grad_key,
        grad_value, dband, length, scale * _LOG2E, *strides, *grad_key.stride()[:3], *grad_value.stride()[:3],
        KV_HEADS=kv_heads, MEMBERS=members, BLOCK_Q=config.queries, BLOCK_K=config.keys, **constants,
        num_warps=config.warps, num_stages=config.stages,
    )  # fmt: skip
    if members != group:
        dkey.copy_(grad_key.view(batch, kv_heads, group, length, head_dim).sum(2))
        dvalue.copy_(grad_value.view(batch, kv_heads, group, length, head_dim).sum(2))
    return dkey, dvalue


def _query_grads(query, key, value, band, first, valid, dout, out, lse, delta, scale, extent):
    batch, heads, length, _ = query.shape
    config = _CONFIGS.query_grads
    dquery = torch.empty_like(query)
    strides, constants = _backward_launch(query, key, value, band, out, extent, valid is not None)
    _query_grads_kernel[(triton.cdiv(length, config.queries), batch * heads)](
        query, key, value, band, first, first if valid is None else valid, dout, lse, delta, dquery,
        length, scale * _LOG2E, *strides, *dquery.stride()[:3],
        HEADS=heads, BLOCK_Q=config.queries, BLOCK_K=config.keys, **constants,
        num_warps=config.warps, num_stages=config.stages,
    )  # fmt: skip
    return dquery


def _band_aligned(band: torch.Tensor) -> bool:
    return band.stride(0) % 16 == 0 and band.stride(1) % 16 == 0


def _require_band_reach(configs: KernelConfigs) -> None:
    widest = max(config.queries + config.keys for config in configs)
    if widest > MAX_TILE_SPAN:
        raise ValueError(
            f"a relative-attention tile spans {widest} query rows plus keys, past the band's MAX_TILE_SPAN of "
            f"{MAX_TILE_SPAN}: its far-side band reads would leave the written columns. Shrink the tile."
        )


class _RelativeAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, states, projection, sinks, first, valid, scale):
        _require_band_reach(_CONFIGS)
        batch, heads, length, head_dim = query.shape
        kv_heads = key.shape[1]
        extent = projection.shape[1]
        layout = band_layout(extent)
        band = build_relative_band(states, projection)
        out = torch.empty(batch, length, heads, head_dim, device=query.device, dtype=query.dtype)
        lse = torch.empty(batch, heads, length, device=query.device, dtype=torch.float32)
        config = _CONFIGS.forward
        _forward_kernel[(triton.cdiv(length, config.queries), batch * heads)](
            query, key, value, band, sinks, first, first if valid is None else valid, out, lse,
            length, scale * _LOG2E,
            *query.stride()[:3], *key.stride()[:3], *value.stride()[:3], *band.stride()[:2], *sinks.stride()[:3],
            out.stride(0), out.stride(2), out.stride(1),
            HEADS=heads, GROUP=heads // kv_heads, HEAD_DIM=head_dim, EXTENT=extent, ROW=layout.row,
            OFFSET=layout.offset, HAS_VALID=valid is not None, BAND_ALIGNED=_band_aligned(band),
            BLOCK_Q=config.queries, BLOCK_K=config.keys,
            num_warps=config.warps, num_stages=config.stages,
        )  # fmt: skip
        ctx.save_for_backward(query, key, value, states, projection, band, sinks, first, valid, out, lse)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, dout):
        query, key, value, states, projection, band, sinks, first, valid, out, lse = ctx.saved_tensors
        batch, heads, length, head_dim = query.shape
        extent = projection.shape[1]
        dout = dout.contiguous()
        delta = torch.empty_like(lse)
        dsinks = torch.empty_like(sinks)
        config = _CONFIGS.query_grads
        _preprocess_kernel[(triton.cdiv(length, config.queries), batch * heads)](
            out, dout, lse, sinks, delta, dsinks, length,
            out.stride(0), out.stride(2), out.stride(1), *sinks.stride()[:3],
            HEADS=heads, HEAD_DIM=head_dim, BLOCK_Q=config.queries, num_warps=4,
        )  # fmt: skip
        # The key/value kernel writes every pair a query reaches, all the band's backward reads.
        dband = torch.empty_like(band)
        dkey, dvalue = _key_value_grads(
            query, key, value, band, first, valid, dout, out, lse, delta, dband, ctx.scale, extent
        )
        dquery = _query_grads(query, key, value, band, first, valid, dout, out, lse, delta, ctx.scale, extent)
        dstates, dprojection = relative_band_backward(
            dband, states, projection, first, ctx.needs_input_grad[3], ctx.needs_input_grad[4]
        )
        return dquery, dkey, dvalue, dstates, dprojection, dsinks, None, None, None


def relative_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    states: torch.Tensor,
    projection: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """``query`` ``[batch, heads, length, head_dim]``, ``key``/``value`` ``[batch, kv_heads, length, head_dim]`` (any
    strides with a unit last one), ``states`` ``[batch, length, heads, d_rel]`` and ``projection``
    ``[d_rel, extent]`` the relative logits' factors, ``sinks`` ``[batch, heads, length, 1]``, ``first`` int32
    ``[batch, length]`` the first key each query reaches (ascending along a row), ``valid`` int32 ``[batch, length]``
    the keys that hold a token or None. Returns the attention output ``[batch, length, heads, head_dim]``, the sink's
    share of the softmax mass removed from it."""
    _require_inputs(query, key, value, states, projection, sinks, first, valid)
    return _RelativeAttention.apply(query, key, value, states, projection, sinks, first, valid, scale)


def warm_relative_attention_kernels(
    device: torch.device, dtype: torch.dtype, heads: int, kv_heads: int, head_dim: int, d_rel: int, extent: int
) -> None:
    """Compile the band, forward and backward kernels at these shapes and dtype, with and without a padding mask, on
    lengths whose band head strides are and are not multiples of 16, and on batches whose key/value-gradient grids
    split a group per query head and do not."""
    keys = _CONFIGS.key_value_grads.keys
    for length, with_valid in itertools.product((2 * keys, 2 * keys + 3), (False, True)):
        filled = _KEY_VALUE_SPLIT_WAVES * _multiprocessors(device)
        for batch in (1, triton.cdiv(filled, kv_heads * triton.cdiv(length, keys))):
            tensors = [
                torch.zeros(batch, count, length, head_dim, device=device, dtype=dtype, requires_grad=True)
                for count in (heads, kv_heads, kv_heads)
            ]
            states = torch.zeros(batch, length, heads, d_rel, device=device, dtype=dtype, requires_grad=True)
            projection = torch.zeros(d_rel, extent, device=device, dtype=dtype)
            sinks = torch.zeros(batch, heads, length, 1, device=device, dtype=dtype, requires_grad=True)
            first = torch.zeros(batch, length, device=device, dtype=torch.int32)
            valid = torch.ones(batch, length, device=device, dtype=torch.int32) if with_valid else None
            out = relative_attention(*tensors, states, projection, sinks, first, valid, head_dim**-0.5)
            out.sum().backward()
