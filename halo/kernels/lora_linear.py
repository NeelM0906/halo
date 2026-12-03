"""A LoRA adapter's contribution to a linear layer, ``base_out + (x @ A^T @ B^T) * scaling`` with ``A`` and ``B`` in
fp32 over a bf16, fp16 or fp32 activation, as PEFT's ``lora.Linear`` computes it. On CUDA one Triton kernel adds the
adapter to the base layer's output and one computes the input's and both factors' gradients, where PEFT's eager chain
launches seven kernels a forward and about nine a backward. Each rounds where the eager chain rounds."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

# ``HALO_FUSED_LORA=0`` runs PEFT's own forward on CUDA too, for a GPU where a LoRA kernel fails to build.
_FUSED_LORA_ENABLED = env_flag("HALO_FUSED_LORA", True)
ACTIVATION_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Rows a program holds, and the input and output columns one pass reads.
_BLOCK_M = 32
_BLOCK_K = 128
_BLOCK_N = 128
_WARPS = 4
# tl.dot takes no dimension under 16; a smaller rank pads with zero rows of A and columns of B.
_MIN_BLOCK_R = 16
MAX_FUSED_RANK = 64
# Backward programs, each summing its rows' share of dA and dB: about one per SM on Hopper and Blackwell.
_MAX_BWD_PROGRAMS = 128


def fused_lora_enabled() -> bool:
    return _FUSED_LORA_ENABLED


# ``rows`` follows the batch's tokens; specialized, a new class of it would compile mid-run.
@triton.jit(do_not_specialize=["rows"])
def _lora_fwd_kernel(
    x_ptr,
    a_ptr,
    b_ptr,
    base_ptr,
    out_ptr,
    xa_ptr,
    rows,
    in_features,
    out_features,
    rank,
    scaling,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    in_row = row < rows
    r = tl.arange(0, BLOCK_R)
    in_r = r < rank
    xa = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    for k0 in range(0, in_features, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        in_k = k < in_features
        x = tl.load(x_ptr + row[:, None] * in_features + k[None, :], mask=in_row[:, None] & in_k[None, :], other=0.0)
        a = tl.load(a_ptr + r[None, :] * in_features + k[:, None], mask=in_k[:, None] & in_r[None, :], other=0.0)
        xa += tl.dot(x.to(tl.float32), a, input_precision="ieee")
    tl.store(xa_ptr + row[:, None] * rank + r[None, :], xa, mask=in_row[:, None] & in_r[None, :])
    for n0 in range(0, out_features, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        mask = in_row[:, None] & (n < out_features)[None, :]
        b = tl.load(
            b_ptr + n[None, :] * rank + r[:, None], mask=in_r[:, None] & (n < out_features)[None, :], other=0.0
        )
        delta = tl.dot(xa, b, input_precision="ieee") * scaling
        offsets = row[:, None] * out_features + n[None, :]
        base = tl.load(base_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offsets, (base + delta).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["rows", "rows_per_program"])
def _lora_bwd_kernel(
    grad_ptr,
    x_ptr,
    a_ptr,
    b_ptr,
    xa_ptr,
    dxa_ptr,
    dx_ptr,
    da_part_ptr,
    db_part_ptr,
    rows,
    rows_per_program,
    in_features,
    out_features,
    rank,
    scaling,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    # t = xa @ B^T and out = base + t * s: dt = g * s, dB = dt^T @ xa and dxa = dt @ B over the output columns,
    # then dA = dxa^T @ x and dx = dxa @ A over the input columns. Each program owns a run of rows, so its share of
    # dxa is complete before it reads it back, and it writes its own partial dA and dB, summed after.
    pid = tl.program_id(0)
    first = pid.to(tl.int64) * rows_per_program
    last = tl.minimum(first + rows_per_program, rows)
    r = tl.arange(0, BLOCK_R)
    in_r = r < rank
    for n0 in range(0, out_features, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        in_n = n < out_features
        b = tl.load(b_ptr + n[:, None] * rank + r[None, :], mask=in_n[:, None] & in_r[None, :], other=0.0)
        db = tl.zeros((BLOCK_N, BLOCK_R), dtype=tl.float32)
        for m0 in range(first, last, BLOCK_M):
            row = m0 + tl.arange(0, BLOCK_M)
            in_row = row < last
            g = tl.load(
                grad_ptr + row[:, None] * out_features + n[None, :], mask=in_row[:, None] & in_n[None, :], other=0.0
            )
            dt = g.to(tl.float32) * scaling
            row_r = row[:, None] * rank + r[None, :]
            mask_r = in_row[:, None] & in_r[None, :]
            xa = tl.load(xa_ptr + row_r, mask=mask_r, other=0.0)
            db += tl.dot(tl.trans(dt), xa, input_precision="ieee")
            dxa = tl.dot(dt, b, input_precision="ieee")
            if n0 > 0:
                dxa += tl.load(dxa_ptr + row_r, mask=mask_r, other=0.0)
            tl.store(dxa_ptr + row_r, dxa, mask=mask_r)
        db_offsets = (pid * out_features + n[:, None]) * rank + r[None, :]
        tl.store(db_part_ptr + db_offsets, db, mask=in_n[:, None] & in_r[None, :])
        # The next chunk, and the input pass, read dxa rows other threads of the program stored.
        tl.debug_barrier()
    for k0 in range(0, in_features, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        in_k = k < in_features
        a = tl.load(a_ptr + r[:, None] * in_features + k[None, :], mask=in_r[:, None] & in_k[None, :], other=0.0)
        da = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
        for m0 in range(first, last, BLOCK_M):
            row = m0 + tl.arange(0, BLOCK_M)
            in_row = row < last
            dxa = tl.load(dxa_ptr + row[:, None] * rank + r[None, :], mask=in_row[:, None] & in_r[None, :], other=0.0)
            mask = in_row[:, None] & in_k[None, :]
            offsets = row[:, None] * in_features + k[None, :]
            x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            da += tl.dot(tl.trans(dxa), x, input_precision="ieee")
            dx = tl.dot(dxa, a, input_precision="ieee")
            tl.store(dx_ptr + offsets, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        da_offsets = (pid * rank + r[:, None]) * in_features + k[None, :]
        tl.store(da_part_ptr + da_offsets, da, mask=in_r[:, None] & in_k[None, :])


def _aligned_rows(tensor: torch.Tensor, width: int) -> torch.Tensor:
    """``tensor`` as contiguous ``[rows, width]``, copied where its pointer is off the 16 bytes Triton specializes on,
    which would compile a second binary."""
    rows = tensor.reshape(-1, width).contiguous()
    return rows if rows.data_ptr() % 16 == 0 else rows.clone()


def _block_r(rank: int) -> int:
    return max(_MIN_BLOCK_R, triton.next_power_of_2(rank))


def _rows_per_program(rows: int) -> int:
    """Row tiles split over at most :data:`_MAX_BWD_PROGRAMS` programs, a fixed count so the factor gradients sum in
    one order on every GPU and the partials stay a few MB at any batch."""
    tiles = triton.cdiv(rows, _BLOCK_M)
    return triton.cdiv(tiles, min(tiles, _MAX_BWD_PROGRAMS)) * _BLOCK_M


class _LoraDelta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base_out, x, lora_a, lora_b, scaling):
        rank, in_features = lora_a.shape
        out_features = lora_b.shape[0]
        x_rows = _aligned_rows(x, in_features)
        base_rows = _aligned_rows(base_out, out_features)
        rows = x_rows.shape[0]
        out = torch.empty_like(base_rows)
        xa = torch.empty(rows, rank, device=x.device, dtype=torch.float32)
        if rows:
            _lora_fwd_kernel[(triton.cdiv(rows, _BLOCK_M),)](
                x_rows,
                lora_a,
                lora_b,
                base_rows,
                out,
                xa,
                rows,
                in_features,
                out_features,
                rank,
                scaling,
                BLOCK_M=_BLOCK_M,
                BLOCK_K=_BLOCK_K,
                BLOCK_N=_BLOCK_N,
                BLOCK_R=_block_r(rank),
                num_warps=_WARPS,
            )
        ctx.save_for_backward(x_rows, lora_a, lora_b, xa)
        ctx.scaling = scaling
        ctx.x_shape = x.shape
        return out.view(base_out.shape)

    @staticmethod
    def backward(ctx, grad_out):
        x_rows, lora_a, lora_b, xa = ctx.saved_tensors
        rank, in_features = lora_a.shape
        out_features = lora_b.shape[0]
        rows = x_rows.shape[0]
        grad = _aligned_rows(grad_out, out_features)
        dx = torch.empty_like(x_rows)
        if not rows:
            return grad_out, dx.view(ctx.x_shape), torch.zeros_like(lora_a), torch.zeros_like(lora_b), None
        rows_per_program = _rows_per_program(rows)
        programs = triton.cdiv(rows, rows_per_program)
        dxa = torch.empty(rows, rank, device=x_rows.device, dtype=torch.float32)
        da_part = torch.empty(programs, rank, in_features, device=x_rows.device, dtype=torch.float32)
        db_part = torch.empty(programs, out_features, rank, device=x_rows.device, dtype=torch.float32)
        _lora_bwd_kernel[(programs,)](
            grad,
            x_rows,
            lora_a,
            lora_b,
            xa,
            dxa,
            dx,
            da_part,
            db_part,
            rows,
            rows_per_program,
            in_features,
            out_features,
            rank,
            ctx.scaling,
            BLOCK_M=_BLOCK_M,
            BLOCK_K=_BLOCK_K,
            BLOCK_N=_BLOCK_N,
            BLOCK_R=_block_r(rank),
            num_warps=_WARPS,
        )
        return grad_out, dx.view(ctx.x_shape), da_part.sum(0), db_part.sum(0), None


def lora_linear_add(
    base_out: torch.Tensor, x: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor, scaling: float
) -> torch.Tensor:
    """CUDA only. ``base_out + (x.float() @ lora_a.T @ lora_b.T) * scaling`` in fp32, rounded to ``base_out``'s dtype:
    ``x`` ``[..., in]`` and ``base_out`` ``[..., out]`` in one bf16, fp16 or fp32 dtype, ``lora_a`` ``[rank, in]`` and
    ``lora_b`` ``[out, rank]`` in fp32, rank at most :data:`MAX_FUSED_RANK`. Raises on any other layout."""
    rank, in_features = lora_a.shape
    if (
        lora_a.dtype != torch.float32
        or lora_b.dtype != torch.float32
        or lora_b.shape[1] != rank
        or not 0 < rank <= MAX_FUSED_RANK
        or x.shape[-1] != in_features
        or base_out.shape[:-1] != x.shape[:-1]
        or base_out.shape[-1] != lora_b.shape[0]
        or x.dtype not in ACTIVATION_DTYPES
        or base_out.dtype != x.dtype
    ):
        raise ValueError(
            f"lora_linear_add takes x [..., in] and base_out [..., out] in one bf16, fp16 or fp32 dtype and fp32 factors "
            f"A [rank, in] and B [out, rank] with 0 < rank <= {MAX_FUSED_RANK}; got x {tuple(x.shape)} {x.dtype}, "
            f"base_out {tuple(base_out.shape)} {base_out.dtype}, A {tuple(lora_a.shape)} {lora_a.dtype}, "
            f"B {tuple(lora_b.shape)} {lora_b.dtype}."
        )
    return _LoraDelta.apply(base_out, x, lora_a.contiguous(), lora_b.contiguous(), float(scaling))


def warm_lora_linear_kernels(
    device: torch.device, dtype: torch.dtype, in_features: int, out_features: int, rank: int
) -> None:
    """Compile one adapter geometry's forward and backward for one token. Rank-local."""
    x = torch.zeros(1, in_features, device=device, dtype=dtype, requires_grad=True)
    base_out = torch.zeros(1, out_features, device=device, dtype=dtype, requires_grad=True)
    lora_a = torch.zeros(rank, in_features, device=device, requires_grad=True)
    lora_b = torch.zeros(out_features, rank, device=device, requires_grad=True)
    out = lora_linear_add(base_out, x, lora_a, lora_b, 1.0)
    torch.autograd.grad(out, [base_out, x, lora_a, lora_b], torch.ones_like(out))
