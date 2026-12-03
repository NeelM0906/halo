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


def _inputs(rows: int, rank: int, generator, *, sliced: bool = False):
    """``sliced`` reads ``x`` one element past an allocation's start, off the 16-byte alignment Triton specializes on."""
    flat = torch.randn(rows * _IN + 1, generator=generator)
    x = (flat[1:] if sliced else flat[:-1]).view(rows, _IN)
    base_out = torch.randn(rows, _OUT, generator=generator)
    lora_a = torch.randn(rank, _IN, generator=generator) / _IN**0.5
    lora_b = torch.randn(_OUT, rank, generator=generator)
    return tuple(t.requires_grad_() for t in (base_out, x, lora_a, lora_b))


def lora_linear_mismatches() -> list[str]:
    """In fp32, where the eager chain rounds nothing, so the two agree to fp32 rounding of the largest entry. Two backward programs at most,
    so each sums several row tiles into its partial factor gradients."""
    generator = torch.Generator().manual_seed(0)
    findings = []
    programs = lora_linear._MAX_BWD_PROGRAMS
    lora_linear._MAX_BWD_PROGRAMS = 2
    try:
        for rank in _RANKS:
            for rows, sliced in ((1, False), (70, False), (130, True)):
                inputs = _inputs(rows, rank, generator, sliced=sliced)
                probe = torch.randn(rows, _OUT, generator=generator)
                scored = []
                for forward in (lora_linear.lora_linear_add, _eager):
                    out = forward(*inputs, _SCALING)
                    scored.append([out.detach(), *torch.autograd.grad((out * probe).sum(), inputs)])
                for name, got, want in zip(
                    ("output", "base grad", "x grad", "A grad", "B grad"), *scored, strict=True
                ):
                    # Relative to the largest entry: the factor gradients sum rows in another order, so an entry
                    # near zero carries the fp32 rounding of its large terms. A missed tile or row is off by O(1).
                    diff = ((got - want).abs().max() / want.abs().max()).item()
                    if diff > 1e-5:
                        findings.append(f"rank {rank}, {rows} rows: {name} max |diff| / max |want| {diff:.3g}")
    finally:
        lora_linear._MAX_BWD_PROGRAMS = programs
    return findings


def _kernels() -> list:
    return [lora_linear._lora_fwd_kernel, lora_linear._lora_bwd_kernel]


def launch_key_findings() -> list[str]:
    """Each launch whose specialization no warm-up launch of its kernel shares, with the arguments that moved."""
    kernels = _kernels()
    with recorded_launch_keys(kernels) as warm_launches:
        for rank in _RANKS:
            lora_linear.warm_lora_linear_kernels(torch.device("cpu"), torch.float32, _IN, _OUT, rank)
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
    findings = set()
    for name, names, key in launches:
        if key not in warmed.get(name, []):
            moved = min((moved_arguments(names, key, ref) for ref in warmed.get(name, [])), key=len, default=names)
            findings.add(f"{name} ({', '.join(moved)})")
    return sorted(findings)
