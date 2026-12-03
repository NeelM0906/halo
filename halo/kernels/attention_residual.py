"""Inkling 2's attention residual read: learned queries attend over a position's block states (its finished blocks and
the partial one) after an unweighted RMS norm, with a softmax over the blocks. On CUDA one Triton program per position
reads the states in place, so no stacked, normalized or score tensor is built or held for the backward."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# One program's hidden columns per pass, and its warps. One warp keeps every reduction over a position's columns
# inside the warp and fits a program per position resident at once: 4 to 15 times faster than four warps at
# Inkling-2-Mini's shapes on one B200.
_BLOCK_H = 256
_FWD_WARPS = 1
_BWD_WARPS = 1
# The fewest block rows a program's tile holds; more round up to a power of two.
_MIN_ROW_TILE = 8


def _row_tile(rows: int) -> int:
    return max(_MIN_ROW_TILE, triton.next_power_of_2(rows))


def _query_tile(num_queries: int) -> int:
    return max(2, triton.next_power_of_2(num_queries))


@triton.jit
def _load_states(block_base, partial_base, row, cols, in_col, is_block, is_partial, hidden):
    """The ``[ROW_TILE, BLOCK_H]`` fp32 tile of a position's rows: finished blocks, then the partial block."""
    mask = is_block[:, None] & in_col[None, :]
    states = tl.load(block_base + row[:, None] * hidden + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    partial = tl.load(partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
    return tl.where(is_partial[:, None], partial[None, :], states)


@triton.jit
def _column(tile, qcol, q):
    return tl.sum(tl.where(qcol[None, :] == q, tile, 0.0), axis=1)


# ``rows`` changes from layer to layer and the strides with the block count; specialized, a new class of either would
# compile mid-run. Strides are in rows of ``hidden``, which stays specialized, so the loads keep their alignment.
@triton.jit(do_not_specialize=["rows", "block_rows", "partial_rows"])
def _residual_fwd_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    rstd_ptr,
    weight_ptr,
    score_ptr,
    rows,
    hidden,
    block_rows,
    partial_rows,
    eps,
    scale,
    NQ: tl.constexpr,
    ROW_TILE: tl.constexpr,
    Q_TILE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    row = tl.arange(0, ROW_TILE)
    qcol = tl.arange(0, Q_TILE)
    is_block = row < rows - 1
    is_partial = row == rows - 1
    block_base = block_ptr + token * block_rows * hidden
    partial_base = partial_ptr + token * partial_rows * hidden
    squares = tl.zeros((ROW_TILE,), dtype=tl.float32)
    scores = tl.zeros((ROW_TILE, Q_TILE), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        states = _load_states(block_base, partial_base, row, cols, in_col, is_block, is_partial, hidden)
        squares += tl.sum(states * states, axis=1)
        for q in tl.static_range(NQ):
            query = tl.load(query_ptr + q * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
            scores += tl.where(qcol[None, :] == q, tl.sum(states * query[None, :], axis=1)[:, None], 0.0)
    rstd = tl.rsqrt(squares / hidden + eps)
    logits = tl.where((row < rows)[:, None], scores * rstd[:, None] * scale, float("-inf"))
    exponent = tl.exp(logits - tl.max(logits, axis=0)[None, :])
    weights = exponent / tl.sum(exponent, axis=0)[None, :]
    stat = token * ROW_TILE + row
    tl.store(rstd_ptr + stat, rstd)
    tl.store(weight_ptr + stat[:, None] * Q_TILE + qcol[None, :], weights)
    tl.store(score_ptr + stat[:, None] * Q_TILE + qcol[None, :], scores)
    # Each output is a weighted sum of the raw rows, the norm folded into the weight.
    mix = weights * rstd[:, None]
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        states = _load_states(block_base, partial_base, row, cols, in_col, is_block, is_partial, hidden)
        for q in tl.static_range(NQ):
            out = tl.sum(states * _column(mix, qcol, q)[:, None], axis=0)
            tl.store(out_ptr + (token * NQ + q) * hidden + cols, out, mask=in_col)


@triton.jit(do_not_specialize=["rows", "block_rows", "partial_rows"])
def _residual_bwd_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    grad_ptr,
    rstd_ptr,
    weight_ptr,
    score_ptr,
    dblock_ptr,
    dpartial_ptr,
    dquery_coef_ptr,
    rows,
    hidden,
    block_rows,
    partial_rows,
    scale,
    NQ: tl.constexpr,
    ROW_TILE: tl.constexpr,
    Q_TILE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # With n_j = r_j * s_j, a = scale * n_j . q, w = softmax_j(a) and o_q = sum_j w_jq * n_j:
    # dn_j = sum_q w_jq * do_q + scale * da_jq * q_q, and ds_j = r_j * dn_j - s_j * r_j^3 * (dn_j . s_j) / hidden.
    token = tl.program_id(0).to(tl.int64)
    row = tl.arange(0, ROW_TILE)
    qcol = tl.arange(0, Q_TILE)
    is_block = row < rows - 1
    is_partial = row == rows - 1
    block_base = block_ptr + token * block_rows * hidden
    partial_base = partial_ptr + token * partial_rows * hidden
    stat = token * ROW_TILE + row
    rstd = tl.load(rstd_ptr + stat)
    weights = tl.load(weight_ptr + stat[:, None] * Q_TILE + qcol[None, :])
    scores = tl.load(score_ptr + stat[:, None] * Q_TILE + qcol[None, :])
    projections = tl.zeros((ROW_TILE, Q_TILE), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        states = _load_states(block_base, partial_base, row, cols, in_col, is_block, is_partial, hidden)
        for q in tl.static_range(NQ):
            grad = tl.load(grad_ptr + (token * NQ + q) * hidden + cols, mask=in_col, other=0.0)
            projections += tl.where(qcol[None, :] == q, tl.sum(states * grad[None, :], axis=1)[:, None], 0.0)
    dweights = projections * rstd[:, None]
    dscores = weights * (dweights - tl.sum(weights * dweights, axis=0)[None, :]) * scale
    tl.store(dquery_coef_ptr + stat[:, None] * Q_TILE + qcol[None, :], dscores * rstd[:, None])
    norm_coef = rstd * rstd * rstd * tl.sum(weights * projections + dscores * scores, axis=1) / hidden
    dblock_base = dblock_ptr + token * (rows - 1) * hidden
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        states = _load_states(block_base, partial_base, row, cols, in_col, is_block, is_partial, hidden)
        dnormed = tl.zeros((ROW_TILE, BLOCK_H), dtype=tl.float32)
        for q in tl.static_range(NQ):
            grad = tl.load(grad_ptr + (token * NQ + q) * hidden + cols, mask=in_col, other=0.0)
            query = tl.load(query_ptr + q * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
            dnormed += _column(weights, qcol, q)[:, None] * grad[None, :]
            dnormed += _column(dscores, qcol, q)[:, None] * query[None, :]
        dstates = rstd[:, None] * dnormed - states * norm_coef[:, None]
        tl.store(
            dblock_base + row[:, None] * hidden + cols[None, :],
            dstates.to(dblock_ptr.dtype.element_ty),
            mask=is_block[:, None] & in_col[None, :],
        )
        dpartial = tl.sum(tl.where(is_partial[:, None], dstates, 0.0), axis=0)
        tl.store(dpartial_ptr + token * hidden + cols, dpartial.to(dpartial_ptr.dtype.element_ty), mask=in_col)


def token_rows(x: torch.Tensor, inner: int, hidden: int) -> tuple[torch.Tensor, int]:
    """``x`` as ``[tokens, inner, hidden]`` with each token's rows contiguous, a view where its strides allow, and its
    token stride in rows of ``hidden``."""
    rows = x.reshape(-1, inner, hidden)
    if rows.stride(-1) != 1 or rows.stride(-2) != hidden or rows.stride(0) % hidden:
        rows = rows.contiguous()
    return rows, rows.stride(0) // hidden


def _validate_layout(block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor) -> None:
    if block_states.dim() < 2 or block_states.shape[:-2] != partial.shape[:-1]:
        raise ValueError(
            f"block states of shape {tuple(block_states.shape)} do not stack over a partial block of shape "
            f"{tuple(partial.shape)}: they need [..., blocks, hidden] beside [..., hidden]."
        )
    if block_states.shape[-1] != partial.shape[-1] or queries.dim() != 2 or queries.shape[-1] != partial.shape[-1]:
        raise ValueError(
            f"queries of shape {tuple(queries.shape)} do not read states of width {partial.shape[-1]}: they need "
            "[num_queries, hidden] at the states' width."
        )


class _AttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial, queries, eps):
        hidden, blocks, num_queries = partial.shape[-1], block_states.shape[-2], queries.shape[0]
        partial_rows, partial_stride = token_rows(partial, 1, hidden)
        tokens = partial_rows.shape[0]
        if blocks:
            block_rows, block_stride = token_rows(block_states, blocks, hidden)
        else:  # never read; a real pointer of the blocks' dtype keeps the warm-up's binary
            block_rows, block_stride = torch.empty(1, device=partial.device, dtype=block_states.dtype), 0
        queries = queries.contiguous()
        row_tile, query_tile = _row_tile(blocks + 1), _query_tile(num_queries)
        options = {"device": partial.device, "dtype": torch.float32}
        out = torch.empty(tokens, num_queries, hidden, **options)
        rstd = torch.empty(tokens, row_tile, **options)
        weights = torch.empty(tokens, row_tile, query_tile, **options)
        scores = torch.empty(tokens, row_tile, query_tile, **options)
        if tokens:
            _residual_fwd_kernel[(tokens,)](
                block_rows,
                partial_rows,
                queries,
                out,
                rstd,
                weights,
                scores,
                blocks + 1,
                hidden,
                block_stride,
                partial_stride,
                eps,
                hidden**-0.5,
                NQ=num_queries,
                ROW_TILE=row_tile,
                Q_TILE=query_tile,
                BLOCK_H=_BLOCK_H,
                num_warps=_FWD_WARPS,
            )
        ctx.save_for_backward(block_rows, partial_rows, queries, rstd, weights, scores)
        ctx.layout = (block_states.shape, block_states.dtype, block_stride, partial.shape, partial_stride)
        return out.view(*partial.shape[:-1], num_queries, hidden)

    @staticmethod
    def backward(ctx, grad_out):
        block_rows, partial_rows, queries, rstd, weights, scores = ctx.saved_tensors
        block_shape, block_dtype, block_stride, partial_shape, partial_stride = ctx.layout
        hidden, blocks, num_queries = partial_shape[-1], block_shape[-2], queries.shape[0]
        tokens = partial_rows.shape[0]
        grad = grad_out.float().contiguous()
        dblock = torch.empty(tokens, blocks, hidden, device=grad.device, dtype=block_dtype)
        dpartial = torch.empty(tokens, hidden, device=grad.device, dtype=partial_rows.dtype)
        dquery_coef = torch.empty_like(weights)
        if tokens:
            _residual_bwd_kernel[(tokens,)](
                block_rows,
                partial_rows,
                queries,
                grad,
                rstd,
                weights,
                scores,
                dblock if blocks else block_rows,
                dpartial,
                dquery_coef,
                blocks + 1,
                hidden,
                block_stride,
                partial_stride,
                hidden**-0.5,
                NQ=num_queries,
                ROW_TILE=rstd.shape[1],
                Q_TILE=weights.shape[2],
                BLOCK_H=_BLOCK_H,
                num_warps=_BWD_WARPS,
            )
        dqueries = None
        if ctx.needs_input_grad[2]:
            # sum over positions and rows of coef[t, j, q] * s[t, j], one fp32 GEMM per row of the stack.
            coef = dquery_coef[:, : blocks + 1, :num_queries]
            dqueries = coef[:, blocks].T @ partial_rows[:, 0].float()
            for block in range(blocks):
                dqueries += coef[:, block].T @ block_rows[:, block].float()
            dqueries = dqueries.to(queries.dtype)
        return dblock.view(block_shape), dpartial.view(partial_shape), dqueries, None


def attention_residual_eager(
    block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """:func:`attention_residual` as two fp32 matmuls and a softmax over the blocks."""
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    hidden = stacked.shape[-1]
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked @ queries.float().T * hidden**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def attention_residual(
    block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """``[..., num_queries, hidden]`` fp32: each query's softmax-weighted sum, over the blocks, of the RMS-normalized
    (unweighted, ``eps``) stack of ``block_states`` ``[..., blocks, hidden]`` and ``partial`` ``[..., hidden]``, scored
    at ``hidden ** -0.5``. Raises on states and queries that do not stack."""
    _validate_layout(block_states, partial, queries)
    if partial.is_cuda:
        return _AttentionResidual.apply(block_states, partial, queries, eps)
    return attention_residual_eager(block_states, partial, queries, eps)


def warm_attention_residual_kernels(
    device: torch.device,
    block_dtype: torch.dtype,
    partial_dtypes: tuple[torch.dtype, ...],
    query_dtype: torch.dtype,
    hidden: int,
    num_queries: int,
    max_blocks: int,
) -> None:
    """Compile the forward and backward for every row tile up to ``max_blocks`` finished blocks, at one position per
    partial dtype. Rank-local."""
    queries = torch.zeros(num_queries, hidden, device=device, dtype=query_dtype, requires_grad=True)
    tiles = {_row_tile(blocks + 1): blocks for blocks in range(max_blocks + 1)}
    for blocks in tiles.values():
        for partial_dtype in partial_dtypes:
            block_states = torch.zeros(1, blocks, hidden, device=device, dtype=block_dtype, requires_grad=True)
            partial = torch.zeros(1, hidden, device=device, dtype=partial_dtype, requires_grad=True)
            out = _AttentionResidual.apply(block_states, partial, queries, 1e-6)
            torch.autograd.grad(out, (block_states, partial, queries), torch.ones_like(out))
