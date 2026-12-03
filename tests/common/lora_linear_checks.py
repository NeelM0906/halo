"""Checks of the fused LoRA kernels (``halo/kernels/lora_linear.py``) under ``TRITON_INTERPRET=1``: the kernel pair
against PEFT's eager chain, forward and backward, and every layout's launch against the binaries the warm-up compiles.
Each returns its findings, empty when the check holds."""

from __future__ import annotations

import torch

from halo.kernels import lora_linear
from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys

# Off every row, input and output tile, with two passes over each width so the backward reads its own dxa back.
_IN = 200
_OUT = 150
_RANKS = (8, 16)
_SCALING = 2.0


def _eager(base_out, x, lora_a, lora_b, scaling):
    """PEFT's ``lora.Linear`` chain past its base layer: the input cast to the factors' fp32, the result rounded back."""
    return (base_out + (x.to(lora_a.dtype) @ lora_a.T @ lora_b.T) * scaling).to(base_out.dtype)


def _eager_autocast(base_out, x, lora_a, lora_b, scaling):
    """The same chain under autocast to ``x``'s dtype: each factor cast to it, each product and the scaled term
    landing in it."""
    xa = x @ lora_a.to(x.dtype).T
    return base_out + (xa @ lora_b.to(x.dtype).T) * scaling


# (activation dtype, factor dtype, lowp, reference, tolerance relative to the largest entry): fp32 agrees to fp32
# rounding, fp16 to an ulp flip where two fp32 sums round apart. fp16 factors over fp16 activations run the autocast
# chain with every cast a no-op.
_MODES = (
    (torch.float32, torch.float32, False, _eager, 1e-5),
    (torch.float16, torch.float32, True, _eager_autocast, 4e-3),
    (torch.float16, torch.float16, True, _eager_autocast, 4e-3),
)


def _inputs(rows: int, rank: int, generator, *, dtype=torch.float32, factor_dtype=torch.float32, sliced: bool = False):
    """``sliced`` reads ``x`` one element past an allocation's start, off the 16-byte alignment Triton specializes on."""
    flat = torch.randn(rows * _IN + 1, generator=generator).to(dtype)
    x = (flat[1:] if sliced else flat[:-1]).view(rows, _IN)
    base_out = torch.randn(rows, _OUT, generator=generator).to(dtype)
    lora_a = (torch.randn(rank, _IN, generator=generator) / _IN**0.5).to(factor_dtype)
    lora_b = torch.randn(_OUT, rank, generator=generator).to(factor_dtype)
    return tuple(t.requires_grad_() for t in (base_out, x, lora_a, lora_b))


def lora_linear_mismatches() -> list[str]:
    """In each mode against the eager chain it replaces. Two backward programs at most, so
    each sums several row tiles into its partial factor gradients."""
    generator = torch.Generator().manual_seed(0)
    findings = []
    programs = lora_linear._MAX_BWD_PROGRAMS
    lora_linear._MAX_BWD_PROGRAMS = 2
    try:
        for dtype, factor_dtype, lowp, eager, tol in _MODES:
            for rank in _RANKS:
                for rows, sliced in ((1, False), (70, False), (130, True)):
                    inputs = _inputs(rows, rank, generator, dtype=dtype, factor_dtype=factor_dtype, sliced=sliced)
                    probe = torch.randn(rows, _OUT, generator=generator).to(dtype)
                    scored = []
                    for forward in (lambda *a: lora_linear.lora_linear_add(*a, lowp), eager):
                        out = forward(*inputs, _SCALING)
                        grads = torch.autograd.grad((out * probe).sum(), inputs)
                        scored.append([t.float() for t in (out.detach(), *grads)])
                    for name, got, want in zip(
                        ("output", "base grad", "x grad", "A grad", "B grad"), *scored, strict=True
                    ):
                        # Relative to the largest entry: the factor gradients sum rows in another order, so an entry
                        # near zero carries the rounding of its large terms. A missed tile or row is off by O(1).
                        diff = ((got - want).abs().max() / want.abs().max()).item()
                        if diff > tol:
                            findings.append(
                                f"{dtype} over {factor_dtype} factors, lowp={lowp}, rank {rank}, {rows} rows: {name} max |diff| / "
                                f"max |want| {diff:.3g}"
                            )
    finally:
        lora_linear._MAX_BWD_PROGRAMS = programs
    return findings


def _kernels() -> list:
    return [lora_linear._lora_fwd_kernel, lora_linear._lora_bwd_kernel]


def launch_key_findings() -> list[str]:
    """Each launch whose specialization no warm-up launch of its kernel shares, with the arguments that moved."""
    kernels = _kernels()
    with recorded_launch_keys(kernels) as warm_launches:
        for dtype in (torch.float32, torch.float16):
            for rank in _RANKS:
                lora_linear.warm_lora_linear_kernels(torch.device("cpu"), dtype, _IN, _OUT, rank)
    warmed: dict[str, list[tuple]] = {}
    for name, _names, key in warm_launches:
        warmed.setdefault(name, []).append(key)
    generator = torch.Generator().manual_seed(1)
    with recorded_launch_keys(kernels) as launches:
        for rank in _RANKS:
            for rows, sliced in ((1, True), (16, False), (33, True), (64, False), (4097, False)):
                inputs = _inputs(rows, rank, generator, sliced=sliced)
                out = lora_linear.lora_linear_add(*inputs, _SCALING)
                torch.autograd.grad(out.sum(), inputs)
            for factor_dtype in (torch.float32, torch.float16):
                for rows, sliced in ((1, True), (33, True), (64, False)):
                    inputs = _inputs(
                        rows, rank, generator, dtype=torch.float16, factor_dtype=factor_dtype, sliced=sliced
                    )
                    out = lora_linear.lora_linear_add(*inputs, _SCALING, lowp=True)
                    torch.autograd.grad(out.sum(), inputs)
    findings = set()
    for name, names, key in launches:
        if key not in warmed.get(name, []):
            moved = min((moved_arguments(names, key, ref) for ref in warmed.get(name, [])), key=len, default=names)
            findings.add(f"{name} ({', '.join(moved)})")
    return sorted(findings)
