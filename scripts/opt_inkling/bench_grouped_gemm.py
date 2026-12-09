"""Time a Triton grouped GEMM against ``F.grouped_mm`` at Inkling-2-Mini's expert projections on one GPU: the forward
of ``gate_up`` and ``down`` and their input gradients, over tokens routed top-8 to 128 experts by a skewed popularity.
Prints one line per (projection, tokens, config) with its time, effective TB/s over the weights and TFLOP/s, and its
largest relative error against ``F.grouped_mm`` in fp32.

    python scripts/opt_inkling/bench_grouped_gemm.py --tokens 1024 --tokens 4096"""

from __future__ import annotations

import argparse
import itertools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

EXPERTS, TOP_K, HIDDEN, INTERMEDIATE = 128, 8, 2304, 1152


@triton.jit(do_not_specialize=["rows_total"])
def _grouped_gemm_kernel(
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
    """One ``[BLOCK_M, BLOCK_N]`` tile of one group's rows: the program's row tile is found among the groups' tiles,
    which every program counts from ``OFFS`` itself."""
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


def triton_grouped_mm(a, b, offs, config):
    block_m, block_n, block_k, warps, stages = config
    rows, k = a.shape
    groups, _, n = b.shape
    out = torch.empty(rows, n, device=a.device, dtype=a.dtype)
    grid = ((triton.cdiv(rows, block_m) + groups) * triton.cdiv(n, block_n),)
    _grouped_gemm_kernel[grid](
        a, b, out, offs, rows, *a.stride(), *b.stride(), *out.stride(),
        N=n, K=k, GROUPS=groups, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=warps, num_stages=stages,
    )  # fmt: skip
    return out


CONFIGS = tuple(itertools.product((64, 128), (128, 256), (64,), (4, 8), (3, 4, 5))) + (
    (64, 128, 128, 4, 3),
    (64, 256, 128, 8, 3),
    (128, 128, 128, 8, 3),
)


def _offsets(tokens: int, generator: torch.Generator) -> torch.Tensor:
    """Group ends of ``tokens`` routed top-k by a Dirichlet popularity, so some experts take several times the mean."""
    popularity = torch.distributions.Dirichlet(torch.full((EXPERTS,), 0.7)).sample()
    picks = torch.multinomial(popularity.expand(tokens, -1), TOP_K, generator=generator)
    counts = torch.bincount(picks.flatten(), minlength=EXPERTS)
    return counts.cumsum(0).to(torch.int32).cuda()


def _projections():
    """(name, K, N, weight is transposed): the stored [E, K, N] weights and the input gradients' [E, N, K] views."""
    return (
        ("gate_up fwd", HIDDEN, 2 * INTERMEDIATE, False),
        ("down fwd", INTERMEDIATE, HIDDEN, False),
        ("gate_up dX", 2 * INTERMEDIATE, HIDDEN, True),
        ("down dX", HIDDEN, INTERMEDIATE, True),
    )


def _bench_projection(name: str, tokens: int, offs: torch.Tensor, k: int, n: int, transposed: bool) -> None:
    rows = int(offs[-1])
    stored = torch.randn(EXPERTS, n, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
    weight = stored.transpose(1, 2) if transposed else stored.transpose(1, 2).contiguous()
    a = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    reference = F.grouped_mm(a, weight, offs=offs).float()
    weight_bytes, flops = weight.numel() * 2, 2 * rows * k * n

    def report(label, fn, error):
        ms = triton.testing.do_bench(fn, warmup=10, rep=50)
        print(
            f"{name:<12} T={tokens:<6} {label:<28} {ms:7.3f} ms  {weight_bytes / ms / 1e9:5.2f} TB/s  "
            f"{flops / ms / 1e9:6.0f} TF/s  err {error:.1e}",
            flush=True,
        )
        return ms

    base = report("F.grouped_mm", lambda: F.grouped_mm(a, weight, offs=offs), 0.0)
    best = (float("inf"), None)
    for config in CONFIGS:
        try:
            got = triton_grouped_mm(a, weight, offs, config).float()
        except triton.runtime.errors.OutOfResources:
            print(f"{name:<12} T={tokens:<6} triton {config} needs more shared memory than the GPU has")
            continue
        error = ((got - reference).norm() / reference.norm()).item()
        ms = report(f"triton {config}", lambda config=config: triton_grouped_mm(a, weight, offs, config), error)
        best = min(best, (ms, config))
    print(f"BEST {name:<12} T={tokens:<6} {best[1]} {best[0]:.3f} ms vs {base:.3f} ms: {base / best[0]:.2f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokens", type=int, action="append")
    args = parser.parse_args()
    print(torch.__version__, triton.__version__, torch.cuda.get_device_name(), flush=True)
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    for tokens in args.tokens or (1024, 2048, 4096, 8192, 16384):
        offs = _offsets(tokens, generator)
        for name, k, n, transposed in _projections():
            _bench_projection(name, tokens, offs, k, n, transposed)


if __name__ == "__main__":
    main()
