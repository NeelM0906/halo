"""Inkling 2's per-head vector norms: the L2 clip of query, key and relative-logit heads (optionally after a learned
per-head scale, and before a per-token log scale) and the unweighted RMS norm of value heads. On CUDA each is one
Triton kernel pair over rows of ``head_dim``, rounding where upstream's eager chain rounds."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_CLIP = 0
_RMS = 1
# Elements one program holds: rows of a head's vector, at least one.
_PROGRAM_ELEMENTS = 2048


@triton.jit
def _scaled_rows(x_ptr, scale_ptr, rows, cols, mask, heads, D: tl.constexpr, HAS_SCALE: tl.constexpr):
    x = tl.load(x_ptr + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        scale = tl.load(scale_ptr + (rows % heads)[:, None] * D + cols[None, :], mask=mask, other=0.0)
        x = x * scale.to(tl.float32)
    return x


# ``n_rows`` follows the batch's tokens; specialized, a new class of it would compile mid-run.
@triton.jit(do_not_specialize=["n_rows", "heads"])
def _head_norm_fwd_kernel(
    x_ptr,
    scale_ptr,
    tau_ptr,
    out_ptr,
    n_rows,
    heads,
    threshold,
    eps,
    MODE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    LOG_SCALE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_D)
    in_row = rows < n_rows
    mask = in_row[:, None] & (cols < D)[None, :]
    x = _scaled_rows(x_ptr, scale_ptr, rows, cols, mask, heads, D, HAS_SCALE)
    if MODE == 0:
        factor = tl.minimum(threshold / (tl.sqrt(tl.sum(x * x, axis=1)) + 1e-6), 1.0)
    else:
        factor = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    out = (x * factor[:, None]).to(out_ptr.dtype.element_ty)
    if LOG_SCALE:
        # Upstream rounds the clipped vector to the input dtype before it scales it by the token's factor.
        tau = tl.load(tau_ptr + rows // heads, mask=in_row, other=1.0)
        out = (out.to(tl.float32) * tau[:, None]).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + rows[:, None] * D + cols[None, :], out, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "heads"])
def _head_norm_bwd_kernel(
    x_ptr,
    scale_ptr,
    tau_ptr,
    grad_ptr,
    dx_ptr,
    dscaled_ptr,
    n_rows,
    heads,
    threshold,
    eps,
    MODE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    LOG_SCALE: tl.constexpr,
    STORE_DSCALED: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    # Clip, y = x * s and n = |y|: out = y * min(t / (n + 1e-6), 1). Where the ratio is at most 1,
    # dy = c * g - y * t * (y . g) / ((n + 1e-6)^2 * n); elsewhere dy = g. RMS: dy = r * g - y * r^3 * (y . g) / D.
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_D)
    in_row = rows < n_rows
    mask = in_row[:, None] & (cols < D)[None, :]
    offsets = rows[:, None] * D + cols[None, :]
    y = _scaled_rows(x_ptr, scale_ptr, rows, cols, mask, heads, D, HAS_SCALE)
    grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if LOG_SCALE:
        # Upstream's gradient crosses the rounding between the clip and the log scale at the input dtype too.
        tau = tl.load(tau_ptr + rows // heads, mask=in_row, other=1.0)
        grad = (grad * tau[:, None]).to(dx_ptr.dtype.element_ty).to(tl.float32)
    dot = tl.sum(y * grad, axis=1)
    if MODE == 0:
        norm = tl.sqrt(tl.sum(y * y, axis=1))
        ratio = threshold / (norm + 1e-6)
        clipped = ratio <= 1.0
        coefficient = tl.where(clipped, ratio * dot / ((norm + 1e-6) * tl.where(clipped, norm, 1.0)), 0.0)
        dy = tl.minimum(ratio, 1.0)[:, None] * grad - y * coefficient[:, None]
    else:
        rstd = tl.rsqrt(tl.sum(y * y, axis=1) / D + eps)
        dy = rstd[:, None] * grad - y * (rstd * rstd * rstd * dot / D)[:, None]
    if STORE_DSCALED:
        tl.store(dscaled_ptr + offsets, dy, mask=mask)
    if HAS_SCALE:
        dy = dy * tl.load(scale_ptr + (rows % heads)[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    tl.store(dx_ptr + offsets, dy.to(dx_ptr.dtype.element_ty), mask=mask)


def _launch(head_dim: int) -> tuple[int, int]:
    block_d = triton.next_power_of_2(head_dim)
    return block_d, max(1, _PROGRAM_ELEMENTS // block_d)


class _HeadNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, tau, mode, threshold, eps):
        head_dim = x.shape[-1]
        heads = x.shape[-2] if mode == _CLIP else 1
        x_rows = x.reshape(-1, head_dim).contiguous()
        out = torch.empty_like(x_rows)
        block_d, block_r = _launch(head_dim)
        n_rows = x_rows.shape[0]
        if n_rows:
            _head_norm_fwd_kernel[(triton.cdiv(n_rows, block_r),)](
                x_rows,
                x_rows if scale is None else scale,
                x_rows if tau is None else tau,
                out,
                n_rows,
                heads,
                threshold,
                eps,
                MODE=mode,
                HAS_SCALE=scale is not None,
                LOG_SCALE=tau is not None,
                D=head_dim,
                BLOCK_D=block_d,
                BLOCK_R=block_r,
            )
        ctx.save_for_backward(x_rows, scale, tau)
        ctx.options = (mode, threshold, eps, x.shape)
        return out.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out):
        x_rows, scale, tau = ctx.saved_tensors
        mode, threshold, eps, shape = ctx.options
        head_dim = shape[-1]
        heads = shape[-2] if mode == _CLIP else 1
        grad = grad_out.reshape(-1, head_dim).contiguous()
        dx = torch.empty_like(x_rows)
        scale_grad = scale is not None and ctx.needs_input_grad[1]
        dscaled = torch.empty(x_rows.shape, device=x_rows.device, dtype=torch.float32) if scale_grad else None
        block_d, block_r = _launch(head_dim)
        n_rows = x_rows.shape[0]
        if n_rows:
            _head_norm_bwd_kernel[(triton.cdiv(n_rows, block_r),)](
                x_rows,
                x_rows if scale is None else scale,
                x_rows if tau is None else tau,
                grad,
                dx,
                x_rows if dscaled is None else dscaled,
                n_rows,
                heads,
                threshold,
                eps,
                MODE=mode,
                HAS_SCALE=scale is not None,
                LOG_SCALE=tau is not None,
                STORE_DSCALED=scale_grad,
                D=head_dim,
                BLOCK_D=block_d,
                BLOCK_R=block_r,
            )
        dscale = None
        if scale_grad:
            # Each head's scale multiplies that head's vector at every token.
            dscale = (dscaled * x_rows.float()).view(-1, heads, head_dim).sum(0).to(scale.dtype)
        return dx.view(shape), dscale, None, None, None, None


def head_l2_clip(
    x: torch.Tensor, threshold: float, scale: torch.Tensor | None = None, token_scale: torch.Tensor | None = None
) -> torch.Tensor:
    """CUDA only. ``x`` ``[..., heads, head_dim]`` times ``scale`` ``[heads, head_dim]`` in fp32, each head's vector
    clipped to L2 norm ``threshold`` and rounded to ``x``'s dtype, then times ``token_scale`` ``[...]`` (fp32, one
    factor a token) and rounded again: ``Inkling2ScaledL2Clip``, ``Inkling2L2Clip`` and ``Inkling2LogScaledL2Clip``."""
    if x.dim() < 2 or (scale is not None and scale.shape != x.shape[-2:]):
        raise ValueError(
            f"a head scale of shape {None if scale is None else tuple(scale.shape)} does not scale heads of shape "
            f"{tuple(x.shape)}: head_l2_clip needs [..., heads, head_dim] and a [heads, head_dim] scale."
        )
    if token_scale is not None:
        token_scale = token_scale.float().expand(x.shape[:-2]).contiguous()
    return _HeadNorm.apply(x, scale, token_scale, _CLIP, float(threshold), 0.0)


def head_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """CUDA only. Each ``[..., head_dim]`` vector of ``x`` RMS-normalized (unweighted, ``eps``) in fp32 and rounded to
    ``x``'s dtype: ``Inkling2UnweightedRMSNorm``."""
    return _HeadNorm.apply(x, None, None, _RMS, 0.0, float(eps))


def warm_head_norm_kernels(
    device: torch.device,
    dtype: torch.dtype,
    head_dim: int,
    *,
    heads: int = 1,
    scale_dtype: torch.dtype | None = None,
    scale_grad: bool = False,
    token_scale: bool = False,
    clip: bool = True,
) -> None:
    """Compile one norm's forward and backward for one token, at its layout and dtypes. Rank-local."""
    x = torch.zeros(1, heads, head_dim, device=device, dtype=dtype, requires_grad=True)
    if not clip:
        out = head_rms_norm(x, 1e-6)
        torch.autograd.grad(out, x, torch.ones_like(out))
        return
    scale = None
    if scale_dtype is not None:
        scale = torch.ones(heads, head_dim, device=device, dtype=scale_dtype, requires_grad=scale_grad)
    tau = torch.ones(1, device=device) if token_scale else None
    out = head_l2_clip(x, 1.0, scale, tau)
    torch.autograd.grad(out, [x, *([scale] if scale_grad else [])], torch.ones_like(out))
