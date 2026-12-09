"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires. On Hopper a
Triton grouped GEMM takes the short receives torch's CUTLASS kernel serves well below the weights' read bandwidth."""

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd import Function

from halo.env import env_flag

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128
# The Triton kernel's one tile: it reads the weights 1.2-1.4x faster than CUTLASS up to this many rows at 128 experts
# and 1152-2304 wide projections on H200, and breaks even near twice as many.
_TRITON_BLOCK_M, _TRITON_BLOCK_N, _TRITON_BLOCK_K, _TRITON_WARPS, _TRITON_STAGES = 128, 256, 64, 8, 4
_TRITON_MAX_ROWS = 16384
_TRITON_MIN_WIDTH = 1024
_TRITON_MAX_GROUPS = 256


@triton.jit(do_not_specialize=["rows_total"])
def _grouped_mm_kernel(
    A,
    B,
    C,
    OFFS,
    rows_total,
    stride_am,
    stride_ak,
    stride_bg,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One ``[BLOCK_M, BLOCK_N]`` output tile of one group. Every program counts the groups' row tiles from ``OFFS``
    itself, so the launch needs no host read of the offsets and replays inside a CUDA graph; the grid holds one spare
    row tile per group for the partial tiles, and programs past the last tile return."""
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    m_tile = pid // num_n
    n_tile = pid % num_n
    groups = tl.arange(0, GROUPS)
    ends = tl.load(OFFS + groups)
    starts = tl.load(OFFS + groups - 1, mask=groups > 0, other=0)
    tiles = (ends - starts + BLOCK_M - 1) // BLOCK_M
    tile_ends = tl.cumsum(tiles, 0)
    if m_tile >= tl.max(tile_ends, 0):
        return
    group = tl.sum((tile_ends <= m_tile).to(tl.int32), 0)
    here = groups == group
    first_tile = tl.sum(tl.where(here, tile_ends - tiles, 0), 0)
    row_start = tl.sum(tl.where(here, starts, 0), 0)
    row_end = tl.sum(tl.where(here, ends, 0), 0)
    rows = row_start + (m_tile - first_tile) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rows < row_end
    cols = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    col_ok = cols < N
    ks = tl.arange(0, BLOCK_K)
    a_ptrs = A + rows[:, None] * stride_am + ks[None, :] * stride_ak
    b_ptrs = B + group.to(tl.int64) * stride_bg + ks[:, None] * stride_bk + cols[None, :] * stride_bn
    acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=row_ok[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=col_ok[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    tl.store(
        C + rows[:, None] * stride_cm + cols[None, :] * stride_cn,
        acc.to(C.dtype.element_ty),
        mask=row_ok[:, None] & col_ok[None, :],
    )


def uses_triton_grouped_mm() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_TRITON_GROUPED_MM", True)


@functools.cache
def _is_sm90(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (9, 0)


def _triton_serves(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> bool:
    """The shapes the kernel was measured faster at: bf16 ``[rows, K] x [groups, K, N]`` on SM90, a power-of-two
    group count, both widths wide and ``K`` a whole number of ``BLOCK_K`` steps, as the K loop loads unmasked."""
    if offs is None or not mat_a.is_cuda or mat_a.dim() != 2 or mat_b.dim() != 3:
        return False
    groups, k, n = mat_b.shape
    return (
        mat_a.dtype == mat_b.dtype == torch.bfloat16
        and mat_a.shape[0] <= _TRITON_MAX_ROWS
        and min(k, n) >= _TRITON_MIN_WIDTH
        and k % _TRITON_BLOCK_K == 0
        and groups <= _TRITON_MAX_GROUPS
        and groups & (groups - 1) == 0
        and offs.shape == (groups,)
        and uses_triton_grouped_mm()
        and _is_sm90(mat_a.device.index)
    )


def _triton_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    rows, k = mat_a.shape
    groups, _, n = mat_b.shape
    out = torch.empty(rows, n, device=mat_a.device, dtype=mat_a.dtype)
    grid = ((triton.cdiv(rows, _TRITON_BLOCK_M) + groups) * triton.cdiv(n, _TRITON_BLOCK_N),)
    _grouped_mm_kernel[grid](
        mat_a, mat_b, out, offs.contiguous(), rows, *mat_a.stride(), *mat_b.stride(), *out.stride(),
        N=n, K=k, GROUPS=groups, BLOCK_M=_TRITON_BLOCK_M, BLOCK_N=_TRITON_BLOCK_N, BLOCK_K=_TRITON_BLOCK_K,
        num_warps=_TRITON_WARPS, num_stages=_TRITON_STAGES,
    )  # fmt: skip
    return out


def _grouped_matmul(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> torch.Tensor:
    if _triton_serves(mat_a, mat_b, offs):
        return _triton_grouped_mm(mat_a, mat_b, offs)
    return F.grouped_mm(mat_a, mat_b, offs=offs)


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = _grouped_matmul(grad_output, mat_b.transpose(-2, -1), offs) if needs_a else None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs)
        return _grouped_matmul(mat_a, mat_b, offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)
