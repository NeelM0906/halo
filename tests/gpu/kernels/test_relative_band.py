#!/usr/bin/env python
"""The relative-logits band (``halo/kernels/relative_band.py``): its bf16 band, and the states and projection gradients
its backward takes from a band gradient whose entries no query reaches hold NaN, are no further from an fp64 reference
than cuBLAS's bf16 ``states @ padded profiles`` is, at Inkling-2-Mini's shape past a tile edge under a sliding window
and on a two-row batch of strided states at a small extent and ``d_rel`` with packed documents, over every column an
attention tile of ``MAX_TILE_SPAN`` reads, those past the extent exactly zero; and at 16,384 tokens it runs forward and
backward faster than that GEMM."""

import time

import torch

from halo.kernels.relative_band import MAX_TILE_SPAN, band_layout, build_relative_band, relative_band_backward
from halo.models.attention.inkling2_relative_flex import _first_keys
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


def _reached(first: torch.Tensor, extent: int) -> torch.Tensor:
    """``[batch, 1, length, row]``: the band entries a query reaches, distance under the extent and past its first key."""
    layout = band_layout(extent)
    distance = layout.offset - torch.arange(layout.row, device=DEV)
    reach = torch.arange(first.shape[1], device=DEV) - first
    return ((distance >= 0) & (distance < extent) & (distance <= reach[..., None])).unsqueeze(1)


def _inputs(batch, length, heads, d_rel, extent, seed, strided=False):
    generator = torch.Generator(device=DEV).manual_seed(seed)
    wide = torch.randn(batch, length, heads, 2 * d_rel if strided else d_rel, device=DEV, generator=generator)
    states = wide[..., :d_rel]
    projection = torch.randn(d_rel, extent, device=DEV, generator=generator) * 0.5
    weight = torch.randn(batch, heads, length, band_layout(extent).row, device=DEV, generator=generator)
    return states, projection, weight


def _reference(build, states, projection, weight, reached, dtype) -> dict[str, torch.Tensor]:
    leaves = [t.detach().to(dtype).requires_grad_() for t in (states, projection)]
    band = build(*leaves)
    (band.double() * weight.double().masked_fill(~reached, 0.0)).sum().backward()
    return {"band": band.detach(), "states": leaves[0].grad, "projection": leaves[1].grad}


def _kernel(states, projection, weight, reached, first) -> dict[str, torch.Tensor]:
    states, projection = states.to(torch.bfloat16), projection.to(torch.bfloat16)
    band = build_relative_band(states, projection)
    assert band.is_contiguous()
    grad_band = weight.to(torch.bfloat16).masked_fill(~reached, float("nan"))
    grad_states, grad_projection = relative_band_backward(grad_band, states, projection, first, True, True)
    return {"band": band, "states": grad_states, "projection": grad_projection}


def _check_against_fp64(batch, length, heads, d_rel, extent, first, seed, strided=False) -> None:
    states, projection, weight = _inputs(batch, length, heads, d_rel, extent, seed, strided)
    reached = _reached(first, extent)
    reference = _reference(_cublas_band, states, projection, weight, reached, torch.float64)
    results = {
        "kernel": _kernel(states, projection, weight, reached, first),
        "cublas": _reference(_cublas_band, states, projection, weight, reached, torch.bfloat16),
    }
    # The columns a tile reads: the far ones down to the widest tile's reach, the negative distances masked.
    layout = band_layout(extent)
    read = slice(layout.offset - extent - MAX_TILE_SPAN + 3, layout.offset + 1)
    for outputs in (reference, *results.values()):
        outputs["band"] = outputs["band"][..., read]
    for name, want in reference.items():
        errors = {path: (got[name].double() - want).abs().max().item() for path, got in results.items()}
        log(f"  {name}: kernel {errors['kernel']:.3e}, cuBLAS bf16 {errors['cublas']:.3e}")
        assert errors["kernel"] <= 1.25 * errors["cublas"] + 1e-6, f"{name}: {errors}"
    past_extent = results["kernel"]["band"][..., : read.stop - extent - read.start]
    assert torch.count_nonzero(past_extent) == 0, "a column past the extent is not zero"


def check_mini_shape() -> None:
    length = 2048 + 3
    positions = torch.arange(length, device=DEV).unsqueeze(0)
    first = _first_keys(positions, MINI["extent"] // 2, 1, length).contiguous()
    _check_against_fp64(1, length, **MINI, first=first, seed=0)


def check_strided_packed_batch_at_small_extent() -> None:
    length = 131
    row0 = torch.cat([torch.arange(n) for n in (70, 40, 21)])
    position_ids = torch.stack([row0, torch.arange(length)]).to(DEV)
    first = torch.cat(
        [_first_keys(position_ids[:1], None, 1, length), _first_keys(position_ids[1:], 24, 1, length)]
    ).contiguous()
    _check_against_fp64(2, length, heads=3, d_rel=4, extent=40, first=first, seed=1, strided=True)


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
    projection = torch.randn(MINI["d_rel"], MINI["extent"], device=DEV, dtype=torch.bfloat16, generator=generator)
    grad = torch.randn(1, MINI["heads"], length, band_layout(MINI["extent"]).row, device=DEV, dtype=torch.bfloat16)
    first = torch.zeros(1, length, device=DEV, dtype=torch.int32)
    leaf = states.detach().requires_grad_()

    def kernel():
        build_relative_band(states, projection)
        relative_band_backward(grad, states, projection, first, True, False)

    times = {
        "kernel": _time(kernel),
        "cublas": _time(lambda: _cublas_band(leaf, projection).backward(grad)),
    }
    log(f"  16,384 tokens, fwd+bwd: kernel {times['kernel']:.2f} ms, cuBLAS {times['cublas']:.2f} ms")
    assert times["kernel"] < times["cublas"], "the band kernel is slower than the cuBLAS GEMM"


@gpu_test_main(exact_world_size=1, prefix="relative_band", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "mini_against_fp64", check_mini_shape)
    record_check(
        checks, "strided_packed_batch_at_small_extent_against_fp64", check_strided_packed_batch_at_small_extent
    )
    record_check(checks, "faster_than_cublas", check_faster_than_cublas)
    return {"checks": checks}


if __name__ == "__main__":
    run()
