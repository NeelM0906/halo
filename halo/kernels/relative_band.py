"""Inkling 2's relative logits in the band layout the relative-attention kernel reads, in Triton, CUDA only: row ``q``
of head ``h`` holds ``states[q, h] @ projection[:, d]`` at column ``offset - d`` for each distance ``d`` under the
extent. The band's row stride is odd, so row ``q`` starts ``q`` elements (mod 8) past an aligned address: each program
here takes the rows of one residue mod 8, whose shared shift lets them store and load 16-byte vectors near memory
bandwidth. The backward reads only the pairs some query reaches."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
# The band's margin on each side of the extent.
_BAND_SLACK = 256
# Elements per 16-byte vector.
_ALIGN = 8
# The widest query rows plus keys an attention tile may span: its far-side band reads stay on written columns.
MAX_TILE_SPAN = _BAND_SLACK - _ALIGN + 1
# A forward tile: query rows of one residue by band columns. The backward walks one row tile across the extent.
_BLOCK_Q = 64
_BLOCK_C = 128
_NUM_WARPS = 4
# The length and the band strides that scale with it change per call; specialized, each divisibility class would
# compile a binary of its own mid-run.
_RUNTIME_ARGUMENTS = ["length", "stride_sb", "stride_bb", "stride_bh"]


class BandLayout(NamedTuple):
    """Row ``q`` of the band holds ``bias[q, d]`` at column ``offset - d``. The columns from ``_ALIGN`` to ``offset``
    are written, zero outside the extent: past ``offset`` the distance is negative, which the attention masks, and
    below ``_ALIGN`` no tile of at most ``MAX_TILE_SPAN`` reaches. ``row - 1`` and ``offset`` are multiples of 16, so
    a tile's entries start 16-byte aligned on every row."""

    row: int
    offset: int


def band_layout(extent: int) -> BandLayout:
    offset = triton.cdiv(extent - 1 + _BAND_SLACK, 16) * 16
    return BandLayout(row=triton.cdiv(offset + _BAND_SLACK, 16) * 16 + 1, offset=offset)


@triton.jit
def _residue_rows(program, BLOCK_Q: tl.constexpr, ALIGN: tl.constexpr):
    """One program's rows, ``BLOCK_Q`` of one residue mod ``ALIGN``, and that residue."""
    residue = program % ALIGN
    rows = (program // ALIGN) * (BLOCK_Q * ALIGN) + tl.arange(0, BLOCK_Q) * ALIGN + residue
    return rows, residue


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _band_kernel(
    S,
    P,
    BAND,
    length,
    stride_sb,
    stride_sl,
    stride_sh,
    stride_pd,
    stride_bb,
    stride_bh,
    HEADS: tl.constexpr,
    D_REL: tl.constexpr,
    EXTENT: tl.constexpr,
    ROW: tl.constexpr,
    OFFSET: tl.constexpr,
    WRITTEN_END: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ALIGN: tl.constexpr,
):
    """Stores each row's aligned span ``[ALIGN, WRITTEN_END)``, columns ``ALIGN - shift`` to ``offset`` at least."""
    batch = tl.program_id(2) // HEADS
    head = tl.program_id(2) % HEADS
    rows, residue = _residue_rows(tl.program_id(0), BLOCK_Q, ALIGN)
    row_ok = rows < length
    base = batch.to(tl.int64) * stride_bb + head.to(tl.int64) * stride_bh
    shift = (base + residue * ROW) % ALIGN
    aligned = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    distance = OFFSET - (aligned - shift)
    dims = tl.arange(0, BLOCK_D)
    dim_ok = dims < D_REL
    states = tl.load(
        S + batch.to(tl.int64) * stride_sb + head * stride_sh + rows[:, None] * stride_sl + dims[None, :],
        mask=row_ok[:, None] & dim_ok[None, :],
        other=0.0,
    )
    profiles = tl.load(
        P + dims[:, None] * stride_pd + distance[None, :],
        mask=dim_ok[:, None] & ((distance >= 0) & (distance < EXTENT))[None, :],
        other=0.0,
    )
    logits = tl.dot(states, profiles)
    row_starts = tl.multiple_of(base + rows.to(tl.int64) * ROW - shift, ALIGN)
    tl.store(
        BAND + row_starts[:, None] + aligned[None, :],
        logits.to(BAND.dtype.element_ty),
        mask=row_ok[:, None] & ((aligned >= ALIGN) & (aligned < WRITTEN_END))[None, :],
    )


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _states_grad_kernel(
    G,
    P,
    FIRST,
    DS,
    length,
    stride_sb,
    stride_sl,
    stride_sh,
    stride_pd,
    stride_bb,
    stride_bh,
    HEADS: tl.constexpr,
    D_REL: tl.constexpr,
    EXTENT: tl.constexpr,
    ROW: tl.constexpr,
    OFFSET: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ALIGN: tl.constexpr,
):
    """``dstates[q, h] = sum_d dband[h, q, offset - d] * projection[:, d]`` over the distances ``q`` reaches, ``d`` at
    most ``q - first[q]`` and under the extent, accumulated in fp32. The aligned loads take whole vectors, and the
    entries no query reaches are dropped after the load."""
    batch = tl.program_id(1) // HEADS
    head = tl.program_id(1) % HEADS
    rows, residue = _residue_rows(tl.program_id(0), BLOCK_Q, ALIGN)
    row_ok = rows < length
    dims = tl.arange(0, BLOCK_D)
    dim_ok = dims < D_REL
    reach = rows - tl.load(FIRST + batch * length + rows, mask=row_ok, other=0)
    base = batch.to(tl.int64) * stride_bb + head.to(tl.int64) * stride_bh
    shift = (base + residue * ROW) % ALIGN
    row_starts = tl.multiple_of(base + rows.to(tl.int64) * ROW - shift, ALIGN)
    acc = tl.zeros((BLOCK_Q, BLOCK_D), dtype=tl.float32)
    # Aligned spans whose shifted columns cover the extent's, offset - extent + 1 to offset.
    for start in tl.static_range((OFFSET - EXTENT + 1) // ALIGN * ALIGN, OFFSET + ALIGN, BLOCK_C):
        aligned = start + tl.arange(0, BLOCK_C)
        distance = OFFSET - (aligned - shift)
        grad = tl.load(G + row_starts[:, None] + aligned[None, :], mask=row_ok[:, None], other=0.0)
        reached = (distance >= 0) & (distance < EXTENT)
        grad = tl.where(reached[None, :] & (distance[None, :] <= reach[:, None]), grad, 0.0)
        profiles = tl.load(
            P + dims[None, :] * stride_pd + distance[:, None], mask=reached[:, None] & dim_ok[None, :], other=0.0
        )
        acc = tl.dot(grad, profiles, acc)
    tl.store(
        DS + batch.to(tl.int64) * stride_sb + head * stride_sh + rows[:, None] * stride_sl + dims[None, :],
        acc.to(DS.dtype.element_ty),
        mask=row_ok[:, None] & dim_ok[None, :],
    )


def _launch_constants(heads: int, d_rel: int, extent: int) -> dict[str, int]:
    layout = band_layout(extent)
    return {
        "HEADS": heads, "D_REL": d_rel, "EXTENT": extent, "ROW": layout.row, "OFFSET": layout.offset,
        "BLOCK_D": max(16, triton.next_power_of_2(d_rel)), "BLOCK_Q": _BLOCK_Q, "BLOCK_C": _BLOCK_C, "ALIGN": _ALIGN,
    }  # fmt: skip


def _row_programs(length: int) -> int:
    """Programs along the rows: per ``_BLOCK_Q * _ALIGN`` rows, one for each residue."""
    return triton.cdiv(length, _BLOCK_Q * _ALIGN) * _ALIGN


def _require_inputs(states: torch.Tensor, projection: torch.Tensor) -> None:
    if not states.is_cuda or states.dtype not in SUPPORTED_DTYPES or projection.dtype != states.dtype:
        raise ValueError(
            f"the relative band is built on CUDA with states and projection in one of {SUPPORTED_DTYPES}, got states "
            f"{states.dtype} on {states.device} and projection {projection.dtype}"
        )
    if states.dim() != 4 or projection.dim() != 2 or states.shape[-1] != projection.shape[0]:
        raise ValueError(
            "the relative band takes states [batch, length, heads, d_rel] and a projection [d_rel, extent], got "
            f"{tuple(states.shape)} and {tuple(projection.shape)}"
        )
    if states.stride(-1) != 1 or projection.stride(-1) != 1:
        raise ValueError(
            f"the relative band reads states and projection with a unit last stride, got {states.stride()} and "
            f"{projection.stride()}"
        )


def build_relative_band(states: torch.Tensor, projection: torch.Tensor) -> torch.Tensor:
    """``states`` ``[batch, length, heads, d_rel]`` mixed by the ``[d_rel, extent]`` profiles into the relative logits
    ``[batch, heads, length, row]`` in ``band_layout(extent)``, contiguous, computed in fp32 and rounded once. Records
    no gradient: :func:`relative_band_backward` is its backward."""
    _require_inputs(states, projection)
    batch, length, heads, d_rel = states.shape
    extent = projection.shape[1]
    layout = band_layout(extent)
    band = torch.empty(batch, heads, length, layout.row, device=states.device, dtype=states.dtype)
    written_end = layout.offset + _ALIGN
    _band_kernel[(_row_programs(length), triton.cdiv(written_end, _BLOCK_C), batch * heads)](
        states, projection, band, length, *states.stride()[:3], projection.stride(0), *band.stride()[:2],
        WRITTEN_END=written_end, **_launch_constants(heads, d_rel, extent), num_warps=_NUM_WARPS,
    )  # fmt: skip
    return band


def relative_band_backward(
    grad_band: torch.Tensor,
    states: torch.Tensor,
    projection: torch.Tensor,
    first: torch.Tensor,
    needs_states: bool,
    needs_projection: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The gradients of :func:`build_relative_band`'s states and projection, each None unless asked for, from a
    contiguous ``grad_band`` read only at the pairs a query reaches: distance ``d`` under the extent and at most
    ``q - first[q]``, ``first`` int32 ``[batch, length]`` the first key each query reaches. Every other entry may hold
    anything."""
    batch, length, heads, d_rel = states.shape
    extent = projection.shape[1]
    layout = band_layout(extent)
    grad_states = grad_projection = None
    if needs_states:
        grad_states = torch.empty_like(states)
        _states_grad_kernel[(_row_programs(length), batch * heads)](
            grad_band, projection, first, grad_states, length, *grad_states.stride()[:3], projection.stride(0),
            *grad_band.stride()[:2], **_launch_constants(heads, d_rel, extent), num_warps=_NUM_WARPS,
        )  # fmt: skip
    if needs_projection:
        # Column offset - d holds distance d: the extent's columns run from distance extent - 1 down to 0.
        columns = grad_band[..., layout.offset - extent + 1 : layout.offset + 1]
        distances = torch.arange(extent - 1, -1, -1, device=first.device)
        reach = torch.arange(length, device=first.device) - first
        columns = columns.masked_fill((distances > reach[..., None]).unsqueeze(1), 0.0)
        grad_projection = torch.einsum("blhr,bhlc->rc", states, columns).flip(-1)
    return grad_states, grad_projection
