"""Inkling 2's relative logits in the band layout the relative-attention kernel reads, in Triton, CUDA only: row ``q``
of head ``h`` holds ``states[q, h] @ projection[:, d]`` at column ``offset - d`` for each distance ``d`` under the
extent, zero elsewhere. The band's row stride is odd, which sends a cuBLAS GEMM writing it to its unaligned kernels;
this one writes it near memory bandwidth, and the backward reads only the pairs some query reaches."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
# The band's margin on each side of the extent, at least the widest attention tile's rows plus keys.
_BAND_SLACK = 256
# A forward tile: query rows by band columns. The backward walks one row tile across the extent's columns.
_BLOCK_Q = 64
_BLOCK_C = 128
_NUM_WARPS = 4
# The length and the band strides that scale with it change per call; specialized, each divisibility class would
# compile a binary of its own mid-run.
_RUNTIME_ARGUMENTS = ["length", "stride_sb", "stride_bb", "stride_bh"]


class BandLayout(NamedTuple):
    """Row ``q`` of the band holds ``bias[q, d]`` at column ``offset - d``; every other column is zero. ``row - 1`` and
    ``offset`` are multiples of 16, so a tile's entries start 16-byte aligned on every row."""

    row: int
    offset: int


def band_layout(extent: int) -> BandLayout:
    offset = triton.cdiv(extent - 1 + _BAND_SLACK, 16) * 16
    return BandLayout(row=triton.cdiv(offset + _BAND_SLACK, 16) * 16 + 1, offset=offset)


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
    BLOCK_D: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    batch = tl.program_id(2) // HEADS
    head = tl.program_id(2) % HEADS
    rows = tl.program_id(0) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    dims = tl.arange(0, BLOCK_D)
    row_ok = rows < length
    dim_ok = dims < D_REL
    distance = OFFSET - cols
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
    base = batch.to(tl.int64) * stride_bb + head.to(tl.int64) * stride_bh
    tl.store(
        BAND + base + rows[:, None].to(tl.int64) * ROW + cols[None, :],
        logits.to(BAND.dtype.element_ty),
        mask=row_ok[:, None] & (cols < ROW)[None, :],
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
):
    """``dstates[q, h] = sum_d dband[h, q, offset - d] * projection[:, d]`` over the distances ``q`` reaches, ``d`` at
    most ``q - first[q]`` and under the extent, accumulated in fp32."""
    batch = tl.program_id(1) // HEADS
    head = tl.program_id(1) % HEADS
    rows = tl.program_id(0) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    dims = tl.arange(0, BLOCK_D)
    row_ok = rows < length
    dim_ok = dims < D_REL
    reach = rows - tl.load(FIRST + batch * length + rows, mask=row_ok, other=0)
    grad_rows = G + batch.to(tl.int64) * stride_bb + head.to(tl.int64) * stride_bh + rows[:, None].to(tl.int64) * ROW
    acc = tl.zeros((BLOCK_Q, BLOCK_D), dtype=tl.float32)
    for start in tl.static_range(OFFSET - EXTENT + 1, OFFSET + 1, BLOCK_C):
        cols = start + tl.arange(0, BLOCK_C)
        col_ok = cols <= OFFSET
        reached = row_ok[:, None] & col_ok[None, :] & ((OFFSET - cols)[None, :] <= reach[:, None])
        grad = tl.load(grad_rows + cols[None, :], mask=reached, other=0.0)
        profiles = tl.load(
            P + dims[None, :] * stride_pd + (OFFSET - cols)[:, None], mask=col_ok[:, None] & dim_ok[None, :], other=0.0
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
        "BLOCK_D": max(16, triton.next_power_of_2(d_rel)), "BLOCK_Q": _BLOCK_Q, "BLOCK_C": _BLOCK_C,
    }  # fmt: skip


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
    _band_kernel[(triton.cdiv(length, _BLOCK_Q), triton.cdiv(layout.row, _BLOCK_C), batch * heads)](
        states, projection, band, length, *states.stride()[:3], projection.stride(0), *band.stride()[:2],
        **_launch_constants(heads, d_rel, extent), num_warps=_NUM_WARPS,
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
        _states_grad_kernel[(triton.cdiv(length, _BLOCK_Q), batch * heads)](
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
