"""Time a persistent Triton grouped GEMM that loads its tiles with TMA against Halo's Triton grouped GEMM and
``F.grouped_mm`` at Inkling-2-Mini's expert projections (forward and input gradients), tokens routed top-8 to 128
experts by a skewed popularity. Prints one line per (projection, tokens, kernel) with its time, TF/s and largest
relative error against ``F.grouped_mm``.

    python scripts/opt_inkling/bench_grouped_gemm_tma.py --tokens 4096 --tokens 16384"""

from __future__ import annotations

import argparse
import itertools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from halo.kernels import grouped_mm as halo_grouped_mm

EXPERTS, TOP_K, HIDDEN, INTERMEDIATE = 128, 8, 2304, 1152


@triton.jit(do_not_specialize=["rows_total"])
def _persistent_kernel(
    a_desc,
    b_desc,
    C,
    OFFS,
    rows_total,
    stride_cm,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TRANS_B: tl.constexpr,
    M_FASTEST: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    STAGES: tl.constexpr,
):
    """Each program walks output tiles ``pid, pid + NUM_PROGRAMS, ...`` over every group's row tiles, counted once
    from ``OFFS``. ``TRANS_B`` reads each group's weight stored ``[N, K]``; otherwise ``[K, N]``."""
    pid = tl.program_id(0)
    num_n: tl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    groups = tl.arange(0, GROUPS)
    ends = tl.load(OFFS + groups)
    starts = tl.load(OFFS + groups - 1, mask=groups > 0, other=0)
    tiles = (ends - starts + BLOCK_M - 1) // BLOCK_M
    tile_ends = tl.cumsum(tiles, 0)
    total_m = tl.max(tile_ends, 0)
    for t in range(pid, total_m * num_n, NUM_PROGRAMS):
        if M_FASTEST:
            m_tile = t % total_m
            n_tile = t // total_m
        else:
            m_tile = t // num_n
            n_tile = t % num_n
        group = tl.sum((tile_ends <= m_tile).to(tl.int32), 0)
        here = groups == group
        first_tile = tl.sum(tl.where(here, tile_ends - tiles, 0), 0)
        row_start = tl.sum(tl.where(here, starts, 0), 0)
        row_end = tl.sum(tl.where(here, ends, 0), 0)
        row0 = row_start + (m_tile - first_tile) * BLOCK_M
        col0 = n_tile * BLOCK_N
        acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        for k in tl.range(0, K, BLOCK_K, num_stages=STAGES):
            a = a_desc.load([row0, k])
            if TRANS_B:
                b = b_desc.load([group * N + col0, k])
                acc = tl.dot(a, b.T, acc)
            else:
                b = b_desc.load([group * K + k, col0])
                acc = tl.dot(a, b, acc)
        rows = row0 + tl.arange(0, BLOCK_M)
        cols = col0 + tl.arange(0, BLOCK_N)
        tl.store(
            C + rows[:, None] * stride_cm + cols[None, :],
            acc.to(C.dtype.element_ty),
            mask=(rows < row_end)[:, None] & (cols < N)[None, :],
        )


def persistent_grouped_mm(a, stored, offs, transposed, config, sms):
    """``a @ w[g]`` per group, ``w`` the ``[E, K, N]`` stored weight, or ``a @ w[g].T`` for ``transposed`` (the input
    gradient of a ``[E, N, K]``-stored weight)."""
    block_m, block_n, block_k, warps, stages, m_fastest = config
    rows, k = a.shape
    groups = stored.shape[0]
    if transposed:
        n = stored.shape[1]
        b_desc = TensorDescriptor.from_tensor(stored.view(groups * n, k), [block_n, block_k])
    else:
        n = stored.shape[2]
        b_desc = TensorDescriptor.from_tensor(stored.view(groups * k, n), [block_k, block_n])
    a_desc = TensorDescriptor.from_tensor(a, [block_m, block_k])
    out = torch.empty(rows, n, device=a.device, dtype=a.dtype)
    _persistent_kernel[(sms,)](
        a_desc, b_desc, out, offs, rows, out.stride(0),
        N=n, K=k, GROUPS=groups, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, TRANS_B=transposed,
        M_FASTEST=m_fastest, NUM_PROGRAMS=sms, STAGES=stages, num_warps=warps,
    )  # fmt: skip
    return out


CONFIGS = tuple(itertools.product((64, 128), (128, 256), (64,), (8,), (3, 4), (False, True))) + tuple(
    itertools.product((128,), (128,), (64, 128), (4,), (3, 4), (False,))
)


def _offsets(tokens: int, generator: torch.Generator) -> torch.Tensor:
    popularity = torch.distributions.Dirichlet(torch.full((EXPERTS,), 0.7)).sample()
    picks = torch.multinomial(popularity.expand(tokens, -1), TOP_K, generator=generator)
    counts = torch.bincount(picks.flatten(), minlength=EXPERTS)
    return counts.cumsum(0).to(torch.int32).cuda()


def _projections():
    """(name, stored weight shape [E, ., .], transposed): forward reads ``[E, K, N]``, an input gradient its
    transpose."""
    return (
        ("gate_up fwd", (EXPERTS, HIDDEN, 2 * INTERMEDIATE), False),
        ("down fwd", (EXPERTS, INTERMEDIATE, HIDDEN), False),
        ("gate_up dX", (EXPERTS, HIDDEN, 2 * INTERMEDIATE), True),
        ("down dX", (EXPERTS, INTERMEDIATE, HIDDEN), True),
    )


def _bench(name, tokens, offs, shape, transposed, sms):
    rows = int(offs[-1])
    stored = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * shape[1] ** -0.5
    weight = stored.transpose(1, 2) if transposed else stored
    k, n = weight.shape[1], weight.shape[2]
    a = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    reference = F.grouped_mm(a, weight, offs=offs).float()
    flops = 2 * rows * k * n

    def report(label, fn):
        error = ((fn().float() - reference).norm() / reference.norm()).item()
        ms = triton.testing.do_bench(fn, warmup=10, rep=60)
        print(f"{name:<12} T={tokens:<6} {label:<36} {ms:7.3f} ms  {flops / ms / 1e9:6.0f} TF/s  err {error:.1e}")
        return ms

    base = report("F.grouped_mm", lambda: F.grouped_mm(a, weight, offs=offs))
    halo_ms = report("halo triton", lambda: halo_grouped_mm._triton_grouped_mm(a, weight, offs))
    best = (float("inf"), None)
    for config in CONFIGS:
        try:
            ms = report(f"tma {config}", lambda c=config: persistent_grouped_mm(a, stored, offs, transposed, c, sms))
        except Exception as error:  # noqa: BLE001 - a config the GPU or compiler refuses is reported, not fatal
            print(f"{name:<12} T={tokens:<6} tma {config} failed: {type(error).__name__}: {str(error)[:120]}")
            continue
        best = min(best, (ms, config))
    print(
        f"BEST {name:<12} T={tokens:<6} {best[1]} {best[0]:.3f} ms; cutlass {base:.3f} ms ({base / best[0]:.2f}x), "
        f"halo triton {halo_ms:.3f} ms ({halo_ms / best[0]:.2f}x)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokens", type=int, action="append")
    args = parser.parse_args()
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    print(torch.__version__, triton.__version__, torch.cuda.get_device_name(), f"{sms} SMs", flush=True)
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    for tokens in args.tokens or (1024, 2048, 4096, 8192, 16384, 20480):
        offs = _offsets(tokens, generator)
        for name, shape, transposed in _projections():
            _bench(name, tokens, offs, shape, transposed, sms)


if __name__ == "__main__":
    main()
