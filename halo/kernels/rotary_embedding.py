"""A Triton kernel pair for the rotate-half rotary embedding of a ``[batch, heads, positions, head_dim]`` query and key:
one launch rotates both, one launch returns both gradients. The forward rounds each product and the sum to the inputs'
dtype as transformers' eager ``x * cos + rotate_half(x) * sin`` does, so it reproduces that form bit for bit; the
backward runs in fp32 and rounds once. Each program is one position of one row, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _rotate_heads(
    x_ptr, out_ptr, cos_lo, cos_hi, sin_lo, sin_hi, batch, position, heads,
    stride_b, stride_h, stride_s, out_stride_b, out_stride_h, out_stride_s,
    HALF: tl.constexpr, BACKWARD: tl.constexpr,
):  # fmt: skip
    dims = tl.arange(0, HALF)
    dtype = out_ptr.dtype.element_ty
    for head in range(heads):
        base = x_ptr + batch * stride_b + head * stride_h + position * stride_s
        lo = tl.load(base + dims).to(tl.float32)
        hi = tl.load(base + HALF + dims).to(tl.float32)
        if BACKWARD:
            # rotate_half(x) = [-hi, lo], whose transpose sends a gradient [g_lo, g_hi] to [g_hi, -g_lo].
            out_lo = lo * cos_lo + hi * sin_hi
            out_hi = hi * cos_hi - lo * sin_lo
        else:
            out_lo = (lo * cos_lo).to(dtype).to(tl.float32) + (-hi * sin_lo).to(dtype).to(tl.float32)
            out_hi = (hi * cos_hi).to(dtype).to(tl.float32) + (lo * sin_hi).to(dtype).to(tl.float32)
        out_base = out_ptr + batch * out_stride_b + head * out_stride_h + position * out_stride_s
        tl.store(out_base + dims, out_lo.to(dtype))
        tl.store(out_base + HALF + dims, out_hi.to(dtype))


# Every integer argument varies with the row length or the gradient's layout; specialized, a length unseen at the
# warm-up would compile a binary mid-run.
_RUNTIME_INTEGERS = (
    "positions", "q_heads", "k_heads", "table_sb", "table_ss", "q_sb", "q_sh", "q_ss", "k_sb", "k_sh", "k_ss",
    "qo_sb", "qo_sh", "qo_ss", "ko_sb", "ko_sh", "ko_ss",
)  # fmt: skip


@triton.jit(do_not_specialize=_RUNTIME_INTEGERS)
def _rotary_kernel(
    q_ptr, k_ptr, q_out_ptr, k_out_ptr, cos_ptr, sin_ptr, positions, q_heads, k_heads,
    table_sb, table_ss, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, qo_sb, qo_sh, qo_ss, ko_sb, ko_sh, ko_ss,
    HALF: tl.constexpr, BACKWARD: tl.constexpr,
):  # fmt: skip
    token = tl.program_id(0).to(tl.int64)
    batch, position = token // positions, token % positions
    dims = tl.arange(0, HALF)
    table = batch * table_sb + position * table_ss
    cos_lo = tl.load(cos_ptr + table + dims).to(tl.float32)
    cos_hi = tl.load(cos_ptr + table + HALF + dims).to(tl.float32)
    sin_lo = tl.load(sin_ptr + table + dims).to(tl.float32)
    sin_hi = tl.load(sin_ptr + table + HALF + dims).to(tl.float32)
    _rotate_heads(
        q_ptr, q_out_ptr, cos_lo, cos_hi, sin_lo, sin_hi, batch, position, q_heads,
        q_sb, q_sh, q_ss, qo_sb, qo_sh, qo_ss, HALF, BACKWARD,
    )  # fmt: skip
    _rotate_heads(
        k_ptr, k_out_ptr, cos_lo, cos_hi, sin_lo, sin_hi, batch, position, k_heads,
        k_sb, k_sh, k_ss, ko_sb, ko_sh, ko_ss, HALF, BACKWARD,
    )  # fmt: skip


def _last_dim_dense(x: torch.Tensor) -> torch.Tensor:
    return x if x.stride(-1) == 1 else x.contiguous()


def _table(t: torch.Tensor, batch: int, positions: int, head_dim: int) -> torch.Tensor:
    """``[batch or 1, positions, head_dim]`` with a dense last dim, broadcast over the batch by a zero stride."""
    t = _last_dim_dense(t)
    if t.dim() != 3 or t.shape[1:] != (positions, head_dim) or t.shape[0] not in (1, batch):
        raise ValueError(f"a rotary table of shape {tuple(t.shape)} does not fit [{batch}, {positions}, {head_dim}]")
    return t.expand(batch, positions, head_dim)


def _rotate(q, k, cos, sin, q_out, k_out, *, backward: bool) -> None:
    batch, q_heads, positions, head_dim = q.shape
    _rotary_kernel[(batch * positions,)](
        q, k, q_out, k_out, cos, sin, positions, q_heads, k.shape[1],
        cos.stride(0), cos.stride(1), *q.stride()[:3], *k.stride()[:3], *q_out.stride()[:3], *k_out.stride()[:3],
        HALF=head_dim // 2, BACKWARD=backward,
        # A contracted multiply-add would skip the product's rounding the eager form keeps in fp32.
        enable_fp_fusion=backward,
    )  # fmt: skip


class _RotaryEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        q, k = _last_dim_dense(q), _last_dim_dense(k)
        batch, _, positions, head_dim = q.shape
        if k.shape[0] != batch or k.shape[2:] != (positions, head_dim) or head_dim % 2:
            raise ValueError(f"query {tuple(q.shape)} and key {tuple(k.shape)} do not share a rotary layout")
        cos, sin = _table(cos, batch, positions, head_dim), _table(sin, batch, positions, head_dim)
        q_out, k_out = torch.empty_like(q), torch.empty_like(k)
        _rotate(q, k, cos, sin, q_out, k_out, backward=False)
        ctx.save_for_backward(cos, sin)
        return q_out, k_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q, grad_k):
        cos, sin = ctx.saved_tensors
        grad_q, grad_k = _last_dim_dense(grad_q), _last_dim_dense(grad_k)
        dq, dk = torch.empty_like(grad_q), torch.empty_like(grad_k)
        _rotate(grad_q, grad_k, cos, sin, dq, dk, backward=True)
        return dq, dk, None, None


def rotary_embedding(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(x * cos + rotate_half(x) * sin)`` for ``x`` in ``[batch, heads, positions, head_dim]`` ``q`` and ``k``
    (any strides with a dense last dim) and ``[batch or 1, positions, head_dim]`` tables broadcast over the heads, in
    the inputs' dtype with the eager form's roundings. The tables take no gradient."""
    return _RotaryEmbedding.apply(q, k, cos, sin)


def warm_rotary_embedding_kernels(
    device: torch.device, dtype: torch.dtype, table_dtype: torch.dtype, q_heads: int, k_heads: int, head_dim: int
) -> None:
    """Compile the forward and backward kernel for one layout. Rank-local."""
    q = torch.zeros(1, q_heads, 1, head_dim, device=device, dtype=dtype, requires_grad=True)
    k = torch.zeros(1, k_heads, 1, head_dim, device=device, dtype=dtype, requires_grad=True)
    table = torch.zeros(1, 1, head_dim, device=device, dtype=table_dtype)
    q_out, k_out = rotary_embedding(q, k, table, table)
    torch.autograd.grad((q_out, k_out), (q, k), (torch.ones_like(q_out), torch.ones_like(k_out)))
