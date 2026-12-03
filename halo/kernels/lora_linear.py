"""A LoRA adapter's contribution to a linear layer, ``base_out + (x @ A^T @ B^T) * scaling``, as PEFT's ``lora.Linear``
computes it: in fp32 over fp32 factors, or in the activation dtype with each matmul's output rounded to it, over
factors held in that dtype or over fp32 factors under autocast. On CUDA one Triton kernel adds the adapter to the base
layer's output and one computes the input's and both factors' gradients, where PEFT's eager chain launches a kernel
per matmul, cast and elementwise step. Each rounds where the eager chain rounds."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

# ``HALO_FUSED_LORA=0`` runs PEFT's own forward on CUDA too, for a GPU where a LoRA kernel fails to build.
_FUSED_LORA_ENABLED = env_flag("HALO_FUSED_LORA", True)
ACTIVATION_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
LOWP_DTYPES = (torch.bfloat16, torch.float16)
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


@triton.jit
def _matmul(a, b, LOWP: tl.constexpr, dtype: tl.constexpr):
    """``a @ b`` in fp32: in low precision both operands rounded to ``dtype`` first, as a matmul in it reads them."""
    if LOWP:
        return tl.dot(a.to(dtype), b.to(dtype))
    return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")


@triton.jit
def _rounded(x, LOWP: tl.constexpr, dtype: tl.constexpr):
    """``x`` through ``dtype`` in low precision, where the eager op's output lands in it; unchanged otherwise."""
    if LOWP:
        return x.to(dtype).to(tl.float32)
    return x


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
    LOWP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    dtype = out_ptr.dtype.element_ty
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
        xa += _matmul(x, a, LOWP, dtype)
    xa = _rounded(xa, LOWP, dtype)
    tl.store(xa_ptr + row[:, None] * rank + r[None, :], xa, mask=in_row[:, None] & in_r[None, :])
    for n0 in range(0, out_features, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        mask = in_row[:, None] & (n < out_features)[None, :]
        b = tl.load(
            b_ptr + n[None, :] * rank + r[:, None], mask=in_r[:, None] & (n < out_features)[None, :], other=0.0
        )
        delta = _rounded(_rounded(_matmul(xa, b, LOWP, dtype), LOWP, dtype) * scaling, LOWP, dtype)
        offsets = row[:, None] * out_features + n[None, :]
        base = tl.load(base_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offsets, (base + delta).to(dtype), mask=mask)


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
    LOWP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    # t = xa @ B^T and out = base + t * s: dt = g * s, dB = dt^T @ xa and dxa = dt @ B over the output columns,
    # then dA = dxa^T @ x and dx = dxa @ A over the input columns. Each program owns a run of rows, so its share of
    # dxa is complete before it reads it back, and it writes its own partial dA and dB, summed after.
    dtype = dx_ptr.dtype.element_ty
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
            dt = _rounded(g.to(tl.float32) * scaling, LOWP, dtype)
            row_r = row[:, None] * rank + r[None, :]
            mask_r = in_row[:, None] & in_r[None, :]
            xa = tl.load(xa_ptr + row_r, mask=mask_r, other=0.0)
            db += _matmul(tl.trans(dt), xa, LOWP, dtype)
            dxa = _matmul(dt, b, LOWP, dtype)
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
            # Summed over every output column, then rounded once, as the eager matmul rounds its output.
            dxa = _rounded(dxa, LOWP, dtype)
            mask = in_row[:, None] & in_k[None, :]
            offsets = row[:, None] * in_features + k[None, :]
            x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
            da += _matmul(tl.trans(dxa), x, LOWP, dtype)
            dx = _matmul(dxa, a, LOWP, dtype)
            tl.store(dx_ptr + offsets, dx.to(dtype), mask=mask)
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


def _factor_grad(parts: torch.Tensor, lowp: torch.dtype | None, dtype: torch.dtype) -> torch.Tensor:
    """The partials' sum in the factor's ``dtype``, through ``lowp`` first where the eager weight gradient lands in
    it: a matmul in that dtype leaves it there, and under autocast it is then cast back to fp32."""
    total = parts.sum(0)
    return total.to(dtype) if lowp is None else total.to(lowp).to(dtype)


class _LoraDelta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base_out, x, lora_a, lora_b, scaling, lowp):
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
                LOWP=lowp is not None,
                BLOCK_M=_BLOCK_M,
                BLOCK_K=_BLOCK_K,
                BLOCK_N=_BLOCK_N,
                BLOCK_R=_block_r(rank),
                num_warps=_WARPS,
            )
        ctx.save_for_backward(x_rows, lora_a, lora_b, xa)
        ctx.scaling = scaling
        ctx.lowp = lowp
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
            return grad_out, dx.view(ctx.x_shape), torch.zeros_like(lora_a), torch.zeros_like(lora_b), None, None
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
            LOWP=ctx.lowp is not None,
            BLOCK_M=_BLOCK_M,
            BLOCK_K=_BLOCK_K,
            BLOCK_N=_BLOCK_N,
            BLOCK_R=_block_r(rank),
            num_warps=_WARPS,
        )
        da, db = _factor_grad(da_part, ctx.lowp, lora_a.dtype), _factor_grad(db_part, ctx.lowp, lora_b.dtype)
        return grad_out, dx.view(ctx.x_shape), da, db, None, None


def lora_linear_add(
    base_out: torch.Tensor,
    x: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    lowp: bool = False,
) -> torch.Tensor:
    """CUDA only. ``base_out + (x @ lora_a.T @ lora_b.T) * scaling`` rounded to ``base_out``'s dtype: ``x`` ``[..., in]``
    and ``base_out`` ``[..., out]`` in one bf16, fp16 or fp32 dtype, ``lora_a`` ``[rank, in]`` and ``lora_b``
    ``[out, rank]`` both in fp32 or both in ``x``'s dtype, rank at most :data:`MAX_FUSED_RANK`. With ``lowp`` each
    matmul reads and lands in ``x``'s bf16 or fp16 dtype, as PEFT's chain runs over factors in that dtype or under
    autocast to it; without it everything runs in fp32 over fp32 factors. Raises on any other layout."""
    rank, in_features = lora_a.shape
    factor_dtypes = (torch.float32, x.dtype) if lowp else (torch.float32,)
    if (
        lora_a.dtype not in factor_dtypes
        or lora_b.dtype != lora_a.dtype
        or lora_b.shape[1] != rank
        or not 0 < rank <= MAX_FUSED_RANK
        or x.shape[-1] != in_features
        or base_out.shape[:-1] != x.shape[:-1]
        or base_out.shape[-1] != lora_b.shape[0]
        or x.dtype not in (LOWP_DTYPES if lowp else ACTIVATION_DTYPES)
        or base_out.dtype != x.dtype
    ):
        raise ValueError(
            f"lora_linear_add takes x [..., in] and base_out [..., out] in one bf16, fp16 or fp32 dtype (bf16 or fp16 "
            f"with lowp) and factors A [rank, in] and B [out, rank] in fp32 (or in x's dtype with lowp) with "
            f"0 < rank <= {MAX_FUSED_RANK}; got x {tuple(x.shape)} {x.dtype}, base_out {tuple(base_out.shape)} "
            f"{base_out.dtype}, A {tuple(lora_a.shape)} {lora_a.dtype}, B {tuple(lora_b.shape)} {lora_b.dtype}, "
            f"lowp={lowp}."
        )
    lowp_dtype = x.dtype if lowp else None
    return _LoraDelta.apply(base_out, x, lora_a.contiguous(), lora_b.contiguous(), float(scaling), lowp_dtype)


def lora_modes(dtype: torch.dtype, factor_dtype: torch.dtype) -> tuple[bool, ...]:
    """The ``lowp`` values a call over ``dtype`` activations and ``factor_dtype`` factors can take: fp32 factors run in
    fp32 or, under autocast, low precision; factors in a bf16 or fp16 activation's own dtype run in low precision."""
    if factor_dtype == torch.float32:
        return (False, True) if dtype in LOWP_DTYPES else (False,)
    return (True,) if factor_dtype == dtype and dtype in LOWP_DTYPES else ()


def warm_lora_linear_kernels(
    device: torch.device, dtype: torch.dtype, in_features: int, out_features: int, rank: int
) -> None:
    """Compile one adapter geometry's forward and backward for one token over ``dtype`` activations, in every mode
    :func:`lora_modes` admits for fp32 factors and for factors in ``dtype``: a trainer may cast its adapters after its
    setup. Rank-local."""
    for factor_dtype in dict.fromkeys((torch.float32, dtype)):
        for lowp in lora_modes(dtype, factor_dtype):
            x = torch.zeros(1, in_features, device=device, dtype=dtype, requires_grad=True)
            base_out = torch.zeros(1, out_features, device=device, dtype=dtype, requires_grad=True)
            lora_a = torch.zeros(rank, in_features, device=device, dtype=factor_dtype, requires_grad=True)
            lora_b = torch.zeros(out_features, rank, device=device, dtype=factor_dtype, requires_grad=True)
            out = lora_linear_add(base_out, x, lora_a, lora_b, 1.0, lowp)
            torch.autograd.grad(out, [base_out, x, lora_a, lora_b], torch.ones_like(out))
