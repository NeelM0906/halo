"""Fused RMSNorm over the last dimension, ``x * rsqrt(mean(x²) + eps) * w`` normalized and weighted in fp32 with one
cast back, as torch's ``F.rms_norm`` computes it. The backward reads each row once for the input gradient and the
weight gradient's per-program partials, where torch runs a second pass over the rows for the weight."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

# ``HALO_FUSED_RMS_NORM=0`` keeps every native-kernel norm on torch's ``F.rms_norm``.
_FUSED_RMS_NORM_ENABLED = env_flag("HALO_FUSED_RMS_NORM", True)

# Widest row one program holds in registers; a wider norm keeps torch's kernel.
MAX_FUSED_WIDTH = 16384
# Elements one program's tile holds: narrow rows (a q/k head) share a program, a hidden-size row takes one.
_TILE_ELEMENTS = 4096
# Backward programs per SM, each walking row tiles with a stride of the grid and keeping one weight-gradient partial.
_BWD_PROGRAMS_PER_SM = 4

_sm_counts: dict[int, int] = {}


def fused_rms_norm_enabled() -> bool:
    return _FUSED_RMS_NORM_ENABLED


def supports_fused_rms_norm(hidden: torch.Tensor, weight: torch.Tensor | None) -> bool:
    """CUDA, a floating row no wider than :data:`MAX_FUSED_WIDTH`, a weight matching it, and autocast off (under
    autocast ``F.rms_norm`` follows the autocast policy, which this kernel does not)."""
    width = hidden.shape[-1] if hidden.dim() else 0
    return (
        _FUSED_RMS_NORM_ENABLED
        and hidden.is_cuda
        and hidden.is_floating_point()
        and 0 < width <= MAX_FUSED_WIDTH
        and (weight is None or (weight.is_cuda and weight.shape == (width,)))
        and not torch.is_autocast_enabled(hidden.device.type)
    )


def _tile(width: int) -> dict:
    """Keyed on the width alone, so a two-row warm-up compiles the binary a full step runs."""
    block_n = triton.next_power_of_2(width)
    return {
        "BLOCK_N": block_n,
        "ROWS": max(1, _TILE_ELEMENTS // block_n),
        "num_warps": 8 if block_n >= 2048 else 4,
    }


def _bwd_programs(device: torch.device, n_blocks: int) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _sm_counts:
        _sm_counts[index] = torch.cuda.get_device_properties(index).multi_processor_count
    return max(1, min(n_blocks, _sm_counts[index] * _BWD_PROGRAMS_PER_SM))


# ``n_rows`` changes with every batch shape; specialized, its classes (1, a multiple of 16, neither) would each
# compile a binary the load-time warm-up never ran.
@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    width,
    eps,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK_N)
    row_in = rows < n_rows
    col_in = cols < width
    mask = row_in[:, None] & col_in[None, :]
    offsets = rows[:, None] * width + cols[None, :]
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / width + eps)
    y = x * rstd[:, None]
    if HAS_WEIGHT:
        y = y * tl.load(w_ptr + cols, mask=col_in, other=0.0).to(tl.float32)[None, :]
    tl.store(y_ptr + offsets, y.to(y_ptr.dtype.element_ty), mask=mask)
    tl.store(rstd_ptr + rows, rstd, mask=row_in)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_bwd_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    dw_partial_ptr,
    n_rows,
    width,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS: tl.constexpr,
):
    # With y = r * x * w and r = rsqrt(mean(x²) + eps): dx = r * (dy * w - x̂ * mean(dy * w * x̂)), dw = Σ dy * x̂.
    program = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    col_in = cols < width
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=col_in, other=0.0).to(tl.float32)
    dw = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for block in range(program, tl.cdiv(n_rows, ROWS), tl.num_programs(0)):
        rows = block.to(tl.int64) * ROWS + tl.arange(0, ROWS)
        row_in = rows < n_rows
        mask = row_in[:, None] & col_in[None, :]
        offsets = rows[:, None] * width + cols[None, :]
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + rows, mask=row_in, other=0.0)
        x_hat = x * rstd[:, None]
        if HAS_WEIGHT:
            dw += tl.sum(dy * x_hat, axis=0)
            dy = dy * w[None, :]
        projection = tl.sum(dy * x_hat, axis=1) / width
        dx = (dy - x_hat * projection[:, None]) * rstd[:, None]
        tl.store(dx_ptr + offsets, dx.to(dx_ptr.dtype.element_ty), mask=mask)
    if HAS_WEIGHT:
        tl.store(dw_partial_ptr + program * width + cols, dw, mask=col_in)


def _rms_norm_forward(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    n_rows, width = x.shape
    y = torch.empty_like(x)
    rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
    if n_rows:
        tile = _tile(width)
        _rms_norm_fwd_kernel[(triton.cdiv(n_rows, tile["ROWS"]),)](
            x, weight if weight is not None else x, y, rstd, n_rows, width, eps, HAS_WEIGHT=weight is not None, **tile
        )
    return y, rstd


def _rms_norm_backward(
    x: torch.Tensor, weight: torch.Tensor | None, rstd: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The input gradient, and the weight's in its dtype (``None`` without a weight)."""
    n_rows, width = x.shape
    dx = torch.empty_like(x)
    tile = _tile(width)
    programs = _bwd_programs(x.device, triton.cdiv(n_rows, tile["ROWS"])) if n_rows else 0
    if not programs:
        return dx, None if weight is None else torch.zeros_like(weight)
    # Every program writes its whole row of partials.
    dw_partial = None if weight is None else torch.empty(programs, width, device=x.device, dtype=torch.float32)
    _rms_norm_bwd_kernel[(programs,)](
        x,
        weight if weight is not None else x,
        grad,
        rstd,
        dx,
        dw_partial if dw_partial is not None else rstd,
        n_rows,
        width,
        HAS_WEIGHT=weight is not None,
        **tile,
    )
    return dx, None if dw_partial is None else dw_partial.sum(0).to(weight.dtype)


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
        shape = hidden.shape
        x = hidden.contiguous().view(-1, shape[-1])
        y, rstd = _rms_norm_forward(x, weight, eps)
        ctx.save_for_backward(x, weight, rstd)
        ctx.shape = shape
        return y.view(shape)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        x, weight, rstd = ctx.saved_tensors
        dx, dw = _rms_norm_backward(x, weight, rstd, grad.contiguous().view(x.shape))
        return dx.view(ctx.shape), dw if ctx.needs_input_grad[1] else None, None


def fused_rms_norm(hidden: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """``F.rms_norm(hidden, (hidden.shape[-1],), weight, eps)`` for ``hidden`` and ``weight`` of one dtype, and
    ``F.rms_norm(hidden.float(), ..., weight.float(), eps).type_as(hidden)`` for a weight of another: fp32 throughout,
    one cast to ``hidden``'s dtype, the weight's gradient in its own dtype. Callers check
    :func:`supports_fused_rms_norm` first."""
    return _FusedRMSNorm.apply(hidden, weight, eps)


def warm_rms_norm_kernels(
    device: torch.device, width: int, dtype: torch.dtype, weight_dtype: torch.dtype | None
) -> None:
    """Compile the forward and backward for one layout on two rows. Rank-local, no collective."""
    hidden = torch.ones(2, width, device=device, dtype=dtype, requires_grad=True)
    weight = None if weight_dtype is None else torch.ones(width, device=device, dtype=weight_dtype, requires_grad=True)
    fused_rms_norm(hidden, weight, 1e-6).sum().backward()
