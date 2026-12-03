#!/usr/bin/env python
"""The fused LoRA kernels under Triton's interpreter, in a fresh process: the kernel pair against PEFT's eager chain,
forward and backward, over misaligned inputs and several row tiles per backward program; and every layout launches a
binary the warm-up compiled, since one compiled mid-run stalls the step."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "LORA_LINEAR_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
{setup}from tests.common.lora_linear_checks import {check}
print({marker!r} + "|".join({check}()))
"""


def _findings(check: str, setup: str = "") -> list[str]:
    return probe_findings(_PROBE.format(setup=setup, check=check, marker=_MARKER), _MARKER)


def test_the_lora_kernels_match_the_eager_chain():
    assert _findings("lora_linear_mismatches") == []


def test_every_layout_launches_the_binaries_the_warm_up_compiled():
    assert _findings("launch_key_findings") == []


def test_the_launch_key_check_fails_its_negative_control():
    """Specialized, the row count classes apart (1, a multiple of 16, neither) from the warm-up's single row."""
    rebuild = (
        "import triton\nfrom halo.kernels import lora_linear\n"
        "lora_linear._lora_fwd_kernel = triton.jit(lora_linear._lora_fwd_kernel.fn)\n"
    )
    findings = _findings("launch_key_findings", rebuild)
    assert findings and all(finding.startswith("_lora_fwd_kernel") for finding in findings), findings
    assert any("rows" in finding for finding in findings), findings


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
