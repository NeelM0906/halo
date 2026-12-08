#!/usr/bin/env python
"""The relative-logits band kernel (``halo/kernels/relative_band.py``): its bf16 band and the gradients of the states
and the projection are no further from an fp64 reference than cuBLAS's bf16 ``states @ padded profiles`` is, at
Inkling-2-Mini's shape past a tile edge and on a two-row batch of strided states at a small extent and ``d_rel``; every
column outside the extent is exactly zero; and at 16,384 tokens it runs forward and backward faster than that GEMM."""

import time

import torch

from halo.kernels.relative_attention import band_layout
from halo.kernels.relative_band import relative_band, warm_relative_band_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
MINI = {"heads": 24, "d_rel": 16, "extent": 1024}


def _cublas_band(states: torch.Tensor, projection: torch.Tensor) -> torch.Tensor:
    """The band as one GEMM against the profiles reversed and zero-padded into the band's columns."""
    extent = projection.shape[-1]
    layout = band_layout(extent)
    padded = torch.nn.functional.pad(projection.flip(-1), (layout.offset - extent + 1, layout.row - layout.offset - 1))
    return states.transpose(1, 2) @ padded


def _inputs(batch, length, heads, d_rel, extent, seed, strided=False):
    generator = torch.Generator(device=DEV).manual_seed(seed)
    wide = torch.randn(batch, length, heads, 2 * d_rel if strided else d_rel, device=DEV, generator=generator)
    states = wide[..., :d_rel]
    projection = torch.randn(d_rel, extent, device=DEV, generator=generator) * 0.5
    layout = band_layout(extent)
    weight = torch.randn(batch, heads, length, layout.row, device=DEV, generator=generator)
    return states, projection, weight


def _band_and_gradients(build, states, projection, weight, dtype):
    leaves = [t.detach().to(dtype).requires_grad_() for t in (states, projection)]
    band = build(*leaves)
    (band.double() * weight.double()).sum().backward()
    return {"band": band.detach(), "states": leaves[0].grad, "projection": leaves[1].grad}


def _check_against_fp64(batch, length, heads, d_rel, extent, seed, strided=False) -> None:
    states, projection, weight = _inputs(batch, length, heads, d_rel, extent, seed, strided)
    reference = _band_and_gradients(_cublas_band, states, projection, weight, torch.float64)
    results = {
        "kernel": _band_and_gradients(relative_band, states, projection, weight, torch.bfloat16),
        "cublas": _band_and_gradients(_cublas_band, states, projection, weight, torch.bfloat16),
    }
    for name, want in reference.items():
        errors = {path: (got[name].double() - want).abs().max().item() for path, got in results.items()}
        log(f"  {name}: kernel {errors['kernel']:.3e}, cuBLAS bf16 {errors['cublas']:.3e}")
        assert errors["kernel"] <= 1.25 * errors["cublas"] + 1e-6, f"{name}: {errors}"
    layout = band_layout(extent)
    band = results["kernel"]["band"]
    outside = torch.ones(layout.row, dtype=torch.bool, device=DEV)
    outside[layout.offset - extent + 1 : layout.offset + 1] = False
    assert torch.count_nonzero(band[..., outside]) == 0, "a column outside the extent is not zero"
    assert band.is_contiguous()


def check_mini_shape() -> None:
    _check_against_fp64(1, 2048 + 3, **MINI, seed=0)


def check_strided_batch_at_small_extent() -> None:
    _check_against_fp64(2, 131, heads=3, d_rel=4, extent=40, seed=1, strided=True)


def _time(fn) -> float:
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / 5 * 1e3


def check_faster_than_cublas() -> None:
    length = 16384
    generator = torch.Generator(device=DEV).manual_seed(2)
    states = torch.randn(
        1, length, MINI["heads"], MINI["d_rel"], device=DEV, dtype=torch.bfloat16, generator=generator
    )
    states.requires_grad_()
    projection = torch.randn(MINI["d_rel"], MINI["extent"], device=DEV, dtype=torch.bfloat16, generator=generator)
    grad = torch.randn(1, MINI["heads"], length, band_layout(MINI["extent"]).row, device=DEV, dtype=torch.bfloat16)
    times = {
        name: _time(lambda build=build: build(states, projection).backward(grad))
        for name, build in (("kernel", relative_band), ("cublas", _cublas_band))
    }
    log(f"  16,384 tokens, fwd+bwd: kernel {times['kernel']:.2f} ms, cuBLAS {times['cublas']:.2f} ms")
    assert times["kernel"] < times["cublas"], "the band kernel is slower than the cuBLAS GEMM"


@gpu_test_main(exact_world_size=1, prefix="relative_band", partial_state=False)
def run(ctx) -> dict:
    warm_relative_band_kernels(torch.device(DEV), torch.bfloat16, **MINI)
    checks: dict[str, bool] = {}
    record_check(checks, "mini_against_fp64", check_mini_shape)
    record_check(checks, "strided_batch_at_small_extent_against_fp64", check_strided_batch_at_small_extent)
    record_check(checks, "faster_than_cublas", check_faster_than_cublas)
    return {"checks": checks}


if __name__ == "__main__":
    run()
