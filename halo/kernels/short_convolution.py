"""Inkling 2's short causal convolutions, static and dynamic, as one Triton kernel each way on CUDA: output ``t`` is
``(sum_lag w[t, lag] * x[t - lag] + x[t]) / divisor`` in fp32, where ``w[t, lag]`` is a per-channel static tap plus,
for a dynamic convolution, a per-token tap shared by each head's channels. A padding token feeds no tap, and a tap
stops at the start of the token's document. The backward writes the static taps' gradient as per-tile partial sums,
so it is deterministic."""

from __future__ import annotations

import itertools

import torch
import triton
import triton.language as tl

# Rows a tile, and a static convolution's tile width: on an H200 at Mini's widths, 16 by 256 ran the forward 4 to 13
# times faster than 32 by 256 and 64 by 128.
_BLOCK_L = 16
_BLOCK_C = 256
_NUM_WARPS = 4
# A dynamic convolution's tile spans one head's channels, so the per-token tap gradient sums inside one program.
_MAX_BLOCK_C = 256
_RUNTIME_ARGUMENTS = ["length", "stride_xb", "stride_pb", "stride_mb", "stride_db"]


@triton.jit
def _source(X, M, x_base, mask_base, rows, cols, col_ok, length, stride_xl, HAS_MASK: tl.constexpr):
    """The tap source at ``rows``: zero before the sequence and past it, and at a padding token."""
    ok = (rows >= 0) & (rows < length)
    x = tl.load(X + x_base + rows[:, None] * stride_xl + cols[None, :], mask=ok[:, None] & col_ok[None, :], other=0.0)
    x = x.to(tl.float32)
    if HAS_MASK:
        x *= tl.load(M + mask_base + rows, mask=ok, other=0).to(tl.float32)[:, None]
    return x


@triton.jit
def _reach(P, position_base, rows, length, lag, HAS_POSITIONS: tl.constexpr):
    """Whether the tap ``lag`` back from ``rows`` stays in the sequence and in the token's document."""
    ok = (rows >= lag) & (rows < length)
    if HAS_POSITIONS:
        ok &= tl.load(P + position_base + rows, mask=rows < length, other=0) >= lag
    return ok


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _forward_kernel(
    X,
    W,
    D,
    P,
    M,
    OUT,
    length,
    channels,
    divisor,
    stride_xb,
    stride_xl,
    stride_pb,
    stride_mb,
    stride_db,
    stride_dl,
    KERNEL: tl.constexpr,
    HEAD_CHANNELS: tl.constexpr,
    HAS_DYNAMIC: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    batch = tl.program_id(2)
    rows = tl.program_id(0) * BLOCK_L + tl.arange(0, BLOCK_L)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    col_ok = cols < channels
    row_ok = rows < length
    x_base = batch * stride_xb
    mask_base = batch * stride_mb
    position_base = batch * stride_pb
    x = tl.load(
        X + x_base + rows[:, None] * stride_xl + cols[None, :], mask=row_ok[:, None] & col_ok[None, :], other=0.0
    ).to(tl.float32)
    acc = tl.zeros([BLOCK_L, BLOCK_C], tl.float32)
    for lag in tl.static_range(KERNEL):
        source = _source(X, M, x_base, mask_base, rows - lag, cols, col_ok, length, stride_xl, HAS_MASK)
        weight = tl.load(W + lag * channels + cols, mask=col_ok, other=0.0).to(tl.float32)[None, :]
        if HAS_DYNAMIC:
            head = (tl.program_id(1) * BLOCK_C) // HEAD_CHANNELS
            dynamic = tl.load(D + batch * stride_db + rows * stride_dl + head * KERNEL + lag, mask=row_ok, other=0.0)
            weight = weight + dynamic.to(tl.float32)[:, None]
        reach = _reach(P, position_base, rows, length, lag, HAS_POSITIONS)
        acc += tl.where(reach[:, None], source * weight, 0.0)
    out = (acc + x) / divisor
    tl.store(
        OUT + x_base + rows[:, None] * stride_xl + cols[None, :],
        out.to(OUT.dtype.element_ty),
        mask=row_ok[:, None] & col_ok[None, :],
    )


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _backward_kernel(
    X,
    W,
    D,
    P,
    M,
    DOUT,
    DX,
    DW_PARTIAL,
    DD,
    length,
    channels,
    divisor,
    stride_xb,
    stride_xl,
    stride_pb,
    stride_mb,
    stride_db,
    stride_dl,
    KERNEL: tl.constexpr,
    HEAD_CHANNELS: tl.constexpr,
    HAS_DYNAMIC: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    STATIC_GRAD: tl.constexpr,
    DYNAMIC_GRAD: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """One tile of rows: dX through the residual and every tap that reads the tile, the static taps' partial gradient
    over the tile's rows and, for a dynamic convolution, the per-token taps' gradient of the tile's head."""
    batch = tl.program_id(2)
    rows = tl.program_id(0) * BLOCK_L + tl.arange(0, BLOCK_L)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    col_ok = cols < channels
    row_ok = rows < length
    x_base = batch * stride_xb
    mask_base = batch * stride_mb
    position_base = batch * stride_pb
    head = (tl.program_id(1) * BLOCK_C) // HEAD_CHANNELS
    tile_ok = row_ok[:, None] & col_ok[None, :]
    grad = tl.load(DOUT + x_base + rows[:, None] * stride_xl + cols[None, :], mask=tile_ok, other=0.0)
    grad = grad.to(tl.float32) / divisor
    # The taps that read row t as their source sit at the rows t + lag.
    through_taps = tl.zeros([BLOCK_L, BLOCK_C], tl.float32)
    for lag in tl.static_range(KERNEL):
        targets = rows + lag
        target_ok = targets < length
        target_grad = tl.load(
            DOUT + x_base + targets[:, None] * stride_xl + cols[None, :],
            mask=target_ok[:, None] & col_ok[None, :],
            other=0.0,
        ).to(tl.float32)
        weight = tl.load(W + lag * channels + cols, mask=col_ok, other=0.0).to(tl.float32)[None, :]
        if HAS_DYNAMIC:
            dynamic = tl.load(
                D + batch * stride_db + targets * stride_dl + head * KERNEL + lag, mask=target_ok, other=0.0
            )
            weight = weight + dynamic.to(tl.float32)[:, None]
        reach = _reach(P, position_base, targets, length, lag, HAS_POSITIONS)
        through_taps += tl.where(reach[:, None], target_grad * weight, 0.0)
        if STATIC_GRAD or DYNAMIC_GRAD:
            source = _source(X, M, x_base, mask_base, rows - lag, cols, col_ok, length, stride_xl, HAS_MASK)
            product = tl.where(_reach(P, position_base, rows, length, lag, HAS_POSITIONS)[:, None], grad * source, 0.0)
            if STATIC_GRAD:
                partial = (batch * tl.num_programs(0) + tl.program_id(0)) * KERNEL + lag
                tl.store(DW_PARTIAL + partial * channels + cols, tl.sum(product, 0), mask=col_ok)
            if DYNAMIC_GRAD:
                offsets = batch * stride_db + rows * stride_dl + head * KERNEL + lag
                tl.store(DD + offsets, tl.sum(product, 1).to(DD.dtype.element_ty), mask=row_ok)
    if HAS_MASK:
        through_taps *= tl.load(M + mask_base + rows, mask=row_ok, other=0).to(tl.float32)[:, None]
    tl.store(
        DX + x_base + rows[:, None] * stride_xl + cols[None, :],
        (grad + through_taps / divisor).to(DX.dtype.element_ty),
        mask=tile_ok,
    )


def _block_channels(channels: int, head_channels: int) -> int:
    return head_channels if head_channels else min(_BLOCK_C, triton.next_power_of_2(channels))


def _require_inputs(states, static_weight, dynamic_weight, positions, padding_mask) -> int:
    """The head width of a dynamic convolution (its tile), 0 for a static one."""
    batch, length, channels = states.shape
    if not states.is_cuda or states.stride(-1) != 1:
        raise ValueError(f"short_convolution runs on CUDA states with a unit channel stride, got {states.device}")
    if static_weight.dim() != 2 or static_weight.shape[1] != channels or not static_weight.is_contiguous():
        raise ValueError(
            f"short_convolution takes contiguous static taps [kernel, {channels}], got {tuple(static_weight.shape)}"
        )
    kernel = static_weight.shape[0]
    for name, tensor in (("positions", positions), ("padding_mask", padding_mask)):
        if tensor is not None and (
            tensor.dim() != 2
            or tensor.shape[0] not in (1, batch)
            or tensor.shape[1] != length
            or tensor.stride(1) != 1
        ):
            raise ValueError(f"short_convolution takes {name} as [batch or 1, {length}], got {tuple(tensor.shape)}")
    if dynamic_weight is None:
        return 0
    heads = dynamic_weight.shape[2] if dynamic_weight.dim() == 4 else 0
    if dynamic_weight.shape != (batch, length, heads, kernel) or dynamic_weight.stride()[2:] != (kernel, 1):
        raise ValueError(
            f"short_convolution takes dynamic taps [batch, length, heads, {kernel}] contiguous over heads and taps, "
            f"got {tuple(dynamic_weight.shape)}"
        )
    head_channels = channels // heads
    if channels % heads or head_channels > _MAX_BLOCK_C or head_channels & (head_channels - 1):
        raise ValueError(
            f"short_convolution's dynamic taps span heads of a power-of-two width up to {_MAX_BLOCK_C} channels, got "
            f"{channels} channels over {heads} heads"
        )
    return head_channels


def _launch_arguments(states, dynamic_weight, positions, padding_mask):
    batch, length, channels = states.shape
    return (
        length,
        channels,
    ), (
        states.stride(0),
        states.stride(1),
        0 if positions is None or positions.shape[0] == 1 else positions.stride(0),
        0 if padding_mask is None or padding_mask.shape[0] == 1 else padding_mask.stride(0),
        0 if dynamic_weight is None else dynamic_weight.stride(0),
        0 if dynamic_weight is None else dynamic_weight.stride(1),
    )


class _ShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, static_weight, dynamic_weight, positions, padding_mask, divisor):
        head_channels = _require_inputs(states, static_weight, dynamic_weight, positions, padding_mask)
        batch, length, channels = states.shape
        block_c = _block_channels(channels, head_channels)
        out = torch.empty_like(states)
        sizes, strides = _launch_arguments(states, dynamic_weight, positions, padding_mask)
        grid = (triton.cdiv(length, _BLOCK_L), triton.cdiv(channels, block_c), batch)
        _forward_kernel[grid](
            states, static_weight, dynamic_weight, positions, padding_mask, out, *sizes, divisor, *strides,
            KERNEL=static_weight.shape[0], HEAD_CHANNELS=max(head_channels, 1), HAS_DYNAMIC=dynamic_weight is not None,
            HAS_POSITIONS=positions is not None, HAS_MASK=padding_mask is not None, BLOCK_L=_BLOCK_L, BLOCK_C=block_c,
            num_warps=_NUM_WARPS,
        )  # fmt: skip
        ctx.save_for_backward(states, static_weight, dynamic_weight, positions, padding_mask)
        ctx.divisor, ctx.head_channels = divisor, head_channels
        return out

    @staticmethod
    def backward(ctx, grad_out):
        states, static_weight, dynamic_weight, positions, padding_mask = ctx.saved_tensors
        batch, length, channels = states.shape
        kernel = static_weight.shape[0]
        block_c = _block_channels(channels, ctx.head_channels)
        grid = (triton.cdiv(length, _BLOCK_L), triton.cdiv(channels, block_c), batch)
        grad_out = grad_out.contiguous() if grad_out.stride() != states.stride() else grad_out
        dx = torch.empty_like(states)
        static_grad = ctx.needs_input_grad[1]
        dynamic_grad = dynamic_weight is not None and ctx.needs_input_grad[2]
        partial = torch.empty(batch * grid[0], kernel, channels, device=states.device, dtype=torch.float32)
        dd = torch.empty_like(dynamic_weight) if dynamic_grad else None
        sizes, strides = _launch_arguments(states, dynamic_weight, positions, padding_mask)
        _backward_kernel[grid](
            states, static_weight, dynamic_weight, positions, padding_mask, grad_out, dx, partial, dd,
            *sizes, ctx.divisor, *strides,
            KERNEL=kernel, HEAD_CHANNELS=max(ctx.head_channels, 1), HAS_DYNAMIC=dynamic_weight is not None,
            HAS_POSITIONS=positions is not None, HAS_MASK=padding_mask is not None, STATIC_GRAD=static_grad,
            DYNAMIC_GRAD=dynamic_grad, BLOCK_L=_BLOCK_L, BLOCK_C=block_c,
            num_warps=_NUM_WARPS,
        )  # fmt: skip
        dw = partial.sum(0).to(static_weight.dtype) if static_grad else None
        return dx, dw, dd, None, None, None


def short_convolution(
    states: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weight: torch.Tensor | None,
    positions: torch.Tensor | None,
    padding_mask: torch.Tensor | None,
    divisor: float,
) -> torch.Tensor:
    """``states`` ``[batch, length, channels]``; ``static_weight`` ``[kernel, channels]``, row ``lag`` weighting the
    token ``lag`` back; ``dynamic_weight`` ``[batch, length, heads, kernel]`` added to the taps of each head's
    channels, or None; ``positions`` ``[batch or 1, length]`` each token's position in its document, a tap reaching
    back only while its lag is at most that position, or None for one document a row; ``padding_mask``
    ``[batch or 1, length]``, zero at a padding token, or None. Returns ``(conv + states) / divisor`` in the states'
    dtype, computed in fp32."""
    return _ShortConvolution.apply(states, static_weight, dynamic_weight, positions, padding_mask, divisor)


def warm_short_convolution_kernels(
    device: torch.device, dtype: torch.dtype, weight_dtype: torch.dtype, channels: int, kernel: int, heads: int | None
) -> None:
    """Compile the forward and backward kernels of one convolution in ``dtype``: with and without positions and a
    padding mask, the static taps' and the dynamic taps' gradients each on and off."""
    length = 2 * _BLOCK_L + 3
    dynamic_grads = (False,) if heads is None else (False, True)
    for with_positions, with_mask, static_grad, dynamic_grad in itertools.product(
        (False, True), (False, True), (False, True), dynamic_grads
    ):
        states = torch.zeros(1, length, channels, device=device, dtype=dtype, requires_grad=True)
        static = torch.zeros(kernel, channels, device=device, dtype=weight_dtype, requires_grad=static_grad)
        dynamic = None
        if heads is not None:
            dynamic = torch.zeros(1, length, heads, kernel, device=device, requires_grad=dynamic_grad)
        positions = torch.arange(length, device=device).unsqueeze(0) if with_positions else None
        mask = torch.ones(1, length, device=device, dtype=torch.int32) if with_mask else None
        short_convolution(states, static, dynamic, positions, mask, 1.0).sum().backward()
