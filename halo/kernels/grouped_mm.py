"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires. On Hopper a
Triton grouped GEMM takes the short receives torch's CUTLASS kernel serves well below the weights' read bandwidth,
and a persistent one loading its tiles with TMA the mid-sized receives and the input gradients."""

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd import Function
from triton.tools.tensor_descriptor import TensorDescriptor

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
# The persistent TMA kernel's one tile. Past the short receives it beats CUTLASS 1.05-1.20x on H200 at Inkling-2-Mini's
# 128 experts and 1152-2304 wide projections, every layout up to this many rows and an input gradient (a weight read
# transposed) at any count; a forward past it holds CUTLASS's large tile, which wins there by up to 10%.
_TMA_BLOCK_M, _TMA_BLOCK_N, _TMA_BLOCK_K, _TMA_WARPS, _TMA_STAGES = 128, 256, 64, 8, 4
_TMA_MAX_FORWARD_ROWS = 65536
# TMA reads a tensor whose base and every stride but the last are multiples of this.
_TMA_ALIGNMENT_BYTES = 16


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


@triton.jit
def _tma_grouped_mm_kernel(
    a_desc,
    b_desc,
    C,
    OFFS,
    stride_cm,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TRANS_B: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    STAGES: tl.constexpr,
):
    """Each program walks the output tiles ``pid, pid + NUM_PROGRAMS, ...`` over every group's row tiles, counted from
    ``OFFS`` on the device. ``b_desc`` reads each group's weight stored ``[K, N]``, or ``[N, K]`` under ``TRANS_B``. A
    tile's rows past its group, and its columns past ``N``, load another group's or zero-filled values that the masked
    store drops."""
    num_n: tl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    groups = tl.arange(0, GROUPS)
    ends = tl.load(OFFS + groups)
    starts = tl.load(OFFS + groups - 1, mask=groups > 0, other=0)
    tiles = (ends - starts + BLOCK_M - 1) // BLOCK_M
    tile_ends = tl.cumsum(tiles, 0)
    for t in range(tl.program_id(0), tl.max(tile_ends, 0) * num_n, NUM_PROGRAMS):
        m_tile = t // num_n
        n_tile = t % num_n
        group = tl.sum((tile_ends <= m_tile).to(tl.int32), 0)
        here = groups == group
        first_tile = tl.sum(tl.where(here, tile_ends - tiles, 0), 0)
        row0 = tl.sum(tl.where(here, starts, 0), 0) + (m_tile - first_tile) * BLOCK_M
        row_end = tl.sum(tl.where(here, ends, 0), 0)
        col0 = n_tile * BLOCK_N
        acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        for k in tl.range(0, K, BLOCK_K, num_stages=STAGES):
            a = a_desc.load([row0, k])
            if TRANS_B:
                acc = tl.dot(a, b_desc.load([group * N + col0, k]).T, acc)
            else:
                acc = tl.dot(a, b_desc.load([group * K + k, col0]), acc)
        rows = row0 + tl.arange(0, BLOCK_M)
        cols = col0 + tl.arange(0, BLOCK_N)
        tl.store(
            C + rows[:, None] * stride_cm + cols[None, :],
            acc.to(C.dtype.element_ty),
            mask=(rows < row_end)[:, None] & (cols < N)[None, :],
        )


def uses_triton_grouped_mm() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_TRITON_GROUPED_MM", True)


@functools.cache
def _is_sm90(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (9, 0)


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _triton_serves(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> bool:
    """The shapes the Triton kernels were measured faster at: bf16 ``[rows, K] x [groups, K, N]`` on SM90, a
    power-of-two group count, both widths wide and ``K`` a whole number of ``BLOCK_K`` steps, as the K loops load
    unmasked."""
    if offs is None or not mat_a.is_cuda or mat_a.dim() != 2 or mat_b.dim() != 3:
        return False
    groups, k, n = mat_b.shape
    return (
        mat_a.dtype == mat_b.dtype == torch.bfloat16
        and min(k, n) >= _TRITON_MIN_WIDTH
        and k % _TRITON_BLOCK_K == 0
        and k % _TMA_BLOCK_K == 0
        and groups <= _TRITON_MAX_GROUPS
        and groups & (groups - 1) == 0
        and offs.shape == (groups,)
        and uses_triton_grouped_mm()
        and _is_sm90(mat_a.device.index)
    )


def _is_tma_readable(tensor: torch.Tensor) -> bool:
    """Contiguous along its last dimension, with a base and other strides TMA can address."""
    size = tensor.element_size()
    return (
        tensor.stride(-1) == 1
        and tensor.data_ptr() % _TMA_ALIGNMENT_BYTES == 0
        and all(stride * size % _TMA_ALIGNMENT_BYTES == 0 for stride in tensor.stride()[:-1])
    )


def _tma_weight(mat_b: torch.Tensor) -> tuple[torch.Tensor, bool] | None:
    """The contiguous weight ``mat_b`` reads, and whether it reads it transposed; None for another layout."""
    if mat_b.is_contiguous():
        return mat_b, False
    stored = mat_b.transpose(-2, -1)
    return (stored, True) if stored.is_contiguous() else None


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


def _tma_grouped_mm(mat_a: torch.Tensor, stored: torch.Tensor, transposed: bool, offs: torch.Tensor) -> torch.Tensor:
    """``mat_a @ stored[g]`` per group, or ``mat_a @ stored[g].T`` when ``transposed``."""
    rows, k = mat_a.shape
    groups = stored.shape[0]
    n = stored.shape[1] if transposed else stored.shape[2]
    if transposed:
        b_desc = TensorDescriptor.from_tensor(stored.view(groups * n, k), [_TMA_BLOCK_N, _TMA_BLOCK_K])
    else:
        b_desc = TensorDescriptor.from_tensor(stored.view(groups * k, n), [_TMA_BLOCK_K, _TMA_BLOCK_N])
    a_desc = TensorDescriptor.from_tensor(mat_a, [_TMA_BLOCK_M, _TMA_BLOCK_K])
    out = torch.empty(rows, n, device=mat_a.device, dtype=mat_a.dtype)
    programs = _sm_count(mat_a.device.index)
    _tma_grouped_mm_kernel[(programs,)](
        a_desc, b_desc, out, offs.contiguous(), out.stride(0),
        N=n, K=k, GROUPS=groups, BLOCK_M=_TMA_BLOCK_M, BLOCK_N=_TMA_BLOCK_N, BLOCK_K=_TMA_BLOCK_K,
        TRANS_B=transposed, NUM_PROGRAMS=programs, STAGES=_TMA_STAGES, num_warps=_TMA_WARPS,
    )  # fmt: skip
    return out


def _grouped_matmul(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> torch.Tensor:
    if _triton_serves(mat_a, mat_b, offs):
        rows = mat_a.shape[0]
        if rows <= _TRITON_MAX_ROWS:
            return _triton_grouped_mm(mat_a, mat_b, offs)
        weight = _tma_weight(mat_b)
        if weight is not None and _is_tma_readable(mat_a) and _is_tma_readable(weight[0]):
            stored, transposed = weight
            if transposed or rows <= _TMA_MAX_FORWARD_ROWS:
                return _tma_grouped_mm(mat_a, stored, transposed, offs)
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


def warm_grouped_mm_kernels(weight: torch.Tensor) -> None:
    """Compile the Triton grouped GEMMs a ``[groups, K, N]`` weight's forward and input gradient launch at a receive of
    each kernel's size, and nothing where they do not serve it."""
    groups, k, _ = weight.shape
    for rows in (_TRITON_MAX_ROWS, _TRITON_MAX_ROWS + 1):
        offs = (torch.arange(1, groups + 1, device=weight.device) * rows // groups).to(torch.int32)
        mat_a = torch.zeros(rows, k, device=weight.device, dtype=weight.dtype, requires_grad=True)
        out = grouped_mm(mat_a, weight.detach(), offs=offs)
        out.backward(torch.zeros_like(out))
