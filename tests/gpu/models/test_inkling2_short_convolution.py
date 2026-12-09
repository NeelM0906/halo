#!/usr/bin/env python
"""Inkling 2's short convolutions on the Triton kernel (``halo/kernels/short_convolution.py``), through the patched
module forwards at Inkling-2-Mini's widths (2,304 channels static, 1,024 over 8 heads static and dynamic, 4 taps):
on a batch of two rows, one left-padded, and on one row of three packed documents, the bf16 output and the gradients
of the states, the taps and the dynamic input are no further from the same modules in fp64 on the CPU than those
modules' own bf16 run there; a batch whose rows pack their own documents gives each row what it gets alone; and the
backward is bitwise repeatable."""

import math

import torch
import transformers.models.inkling2.modeling_inkling2 as modeling

from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN, KV_HIDDEN, KV_HEADS, TAPS, LENGTH = 2304, 1024, 8, 4, 1000
PADDING = 37
DOCUMENTS = (420, 3, 377, 200)


def _module(kind: str) -> torch.nn.Module:
    torch.manual_seed(0)
    if kind == "dynamic":
        module = modeling.Inkling2DynamicShortConvolution(KV_HIDDEN, HIDDEN, KV_HEADS, TAPS, 0, 0)
        torch.nn.init.normal_(module.static_weight, std=TAPS**-0.5)
        torch.nn.init.normal_(module.weight_proj.weight, std=HIDDEN**-0.5)
        return module.to(torch.bfloat16)
    channels = HIDDEN if kind == "post" else KV_HIDDEN
    module = modeling.Inkling2ShortConvolution(channels, TAPS, 0, 0)
    torch.nn.init.normal_(module.conv1d.weight, std=TAPS**-0.5)
    # The model keeps the key and value convolutions in fp32, the post-block ones in its dtype.
    return module.to(torch.bfloat16 if kind == "post" else torch.float32)


def _layout(packed: bool, device) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """``position_ids``, the padding mask and the batch size of one layout."""
    if packed:
        positions = torch.cat([torch.arange(n) for n in DOCUMENTS]).unsqueeze(0)
        return positions.to(device), None, 1
    mask = torch.ones(2, LENGTH, dtype=torch.long)
    mask[1, :PADDING] = 0
    return torch.arange(LENGTH).unsqueeze(0).to(device), mask.to(device), 2


def _run(module, kind, packed, device, dtype, inputs) -> dict[str, torch.Tensor]:
    """Output and gradients of one forward of ``module`` (moved to ``device``; to ``dtype`` when fp64)."""
    module = module.to(device)
    if dtype == torch.float64:
        module = module.double()
    module.zero_grad(set_to_none=True)
    positions, mask, _ = _layout(packed, device)
    states = inputs["states"].to(device, dtype if dtype == torch.float64 else torch.bfloat16).detach().requires_grad_()
    leaves = {"states": states}
    module.document_positions = positions
    try:
        if kind == "dynamic":
            dynamic_input = inputs["dynamic_input"].to(device, states.dtype).detach().requires_grad_()
            leaves["dynamic_input"] = dynamic_input
            out = module(states, dynamic_input, conv_mask=mask)
        else:
            out = module(states, conv_mask=mask)
    finally:
        module.document_positions = None
    rows = torch.ones(out.shape[:2], device=device, dtype=torch.float64) if mask is None else mask.double()
    (out.double().square() * rows[..., None]).mean().backward()
    results = {"output": (out.detach().double() * rows[..., None]).cpu()}
    results.update({name: leaf.grad.double().cpu() for name, leaf in leaves.items()})
    results.update({name: param.grad.double().cpu() for name, param in module.named_parameters()})
    return results


def _inputs(kind: str, batch: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    channels = HIDDEN if kind == "post" else KV_HIDDEN
    inputs = {"states": torch.randn(batch, LENGTH, channels, dtype=torch.float64, generator=generator)}
    if kind == "dynamic":
        inputs["dynamic_input"] = torch.randn(batch, LENGTH, HIDDEN, dtype=torch.float64, generator=generator)
    return inputs


def check_against_fp64(kind: str, packed: bool) -> None:
    module = _module(kind)
    inputs = _inputs(kind, _layout(packed, "cpu")[2])
    reference = _run(module, kind, packed, "cpu", torch.float64, inputs)
    errors = {}
    for label, device in (("eager", "cpu"), ("kernel", DEV)):
        got = _run(_module(kind), kind, packed, device, None, inputs)
        errors[label] = {n: ((got[n] - reference[n]).norm() / reference[n].norm()).item() for n in reference}
    for name in reference:
        log(
            f"    {kind} packed={packed} {name}: eager {errors['eager'][name]:.2e}, kernel {errors['kernel'][name]:.2e}"
        )
        assert math.isfinite(errors["kernel"][name])
        assert errors["kernel"][name] <= 1.25 * errors["eager"][name] + 1e-4, (
            f"the kernel's {name} is further from fp64 than eager bf16's: {errors['kernel'][name]:.2e} against "
            f"{errors['eager'][name]:.2e}"
        )


def _forward_rows(module, kind: str, inputs: dict[str, torch.Tensor], positions: torch.Tensor) -> dict:
    """Output and gradients of one kernel forward over ``inputs``' rows with one ``position_ids`` row each."""
    module.zero_grad(set_to_none=True)
    leaves = {name: value.to(DEV, torch.bfloat16).detach().requires_grad_() for name, value in inputs.items()}
    module.document_positions = positions.to(DEV)
    try:
        args = (leaves["states"], leaves["dynamic_input"]) if kind == "dynamic" else (leaves["states"],)
        out = module(*args)
    finally:
        module.document_positions = None
    out.float().square().sum().backward()
    results = {"output": out.detach().float()}
    results.update({name: leaf.grad.float() for name, leaf in leaves.items()})
    results.update({name: param.grad.float() for name, param in module.named_parameters()})
    return results


def _summed_gradient_tolerance(module, name: str) -> float:
    """A gradient summed in one launch against two rounded apart differs by the parameter dtype's rounding."""
    parameters = dict(module.named_parameters())
    return 1e-5 if name not in parameters else max(1e-5, 2 * torch.finfo(parameters[name].dtype).eps)


def check_rows_with_their_own_documents(kind: str) -> None:
    """A batch whose rows each pack their own documents gives every row the output and input gradients that row gets
    alone, and the taps' gradient their sum: bit for bit where no GEMM runs (a dynamic convolution projects its taps,
    which cuBLAS may tile by the batch's rows)."""
    module = _module(kind).to(DEV)
    inputs = _inputs(kind, 2)
    rows = (DOCUMENTS, DOCUMENTS[::-1])
    positions = torch.stack([torch.cat([torch.arange(n) for n in documents]) for documents in rows])
    batch = _forward_rows(module, kind, inputs, positions)
    alone = [
        _forward_rows(
            module, kind, {name: value[row : row + 1] for name, value in inputs.items()}, positions[row : row + 1]
        )
        for row in range(2)
    ]
    for name in batch:
        per_row = name in inputs or name == "output"
        expected = torch.cat([a[name] for a in alone]) if per_row else alone[0][name] + alone[1][name]
        if per_row and kind != "dynamic":
            assert torch.equal(batch[name], expected), f"{name} differs from the rows alone"
            continue
        gap = ((batch[name] - expected).norm() / expected.norm()).item()
        assert gap < _summed_gradient_tolerance(module, name), f"{name}: the batch's is {gap:.2e} from the rows' alone"


def check_backward_repeatable() -> None:
    inputs = _inputs("dynamic", 2)
    runs = [_run(_module("dynamic"), "dynamic", False, DEV, None, inputs) for _ in range(2)]
    for name in runs[0]:
        assert torch.equal(runs[0][name], runs[1][name]), f"{name} differs between two identical calls"


@gpu_test_main(exact_world_size=1, prefix="inkling2_short_convolution", partial_state=False)
def run(ctx) -> dict:
    torch.set_float32_matmul_precision("highest")
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    for kind in ("post", "key_value", "dynamic"):
        for packed in (False, True):
            label = f"{kind}_{'packed' if packed else 'padded'}_against_fp64"
            record_check(checks, label, lambda kind=kind, packed=packed: check_against_fp64(kind, packed))
        record_check(
            checks,
            f"{kind}_rows_with_their_own_documents",
            lambda kind=kind: check_rows_with_their_own_documents(kind),
        )
    record_check(checks, "backward_repeatable", check_backward_repeatable)
    return {"checks": checks}


if __name__ == "__main__":
    run()
