#!/usr/bin/env python
"""Inkling 2's attention-residual, message-gate and head-norm kernels under Triton's interpreter, in a fresh process:
each kernel pair against its eager form or upstream's module, forward and backward, over strided views; and every
layout launches a binary the load's warm-up compiled, since one compiled mid-run stalls the step."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "INKLING2_KERNEL_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
{setup}from tests.common.inkling2_kernel_checks import {check}
print({marker!r} + "|".join({check}()))
"""


def _findings(check: str, setup: str = "") -> list[str]:
    return probe_findings(_PROBE.format(setup=setup, check=check, marker=_MARKER), _MARKER)


def test_the_attention_residual_kernels_match_the_eager_read():
    assert _findings("attention_residual_mismatches") == []


def test_the_message_gate_kernels_match_the_eager_gate():
    assert _findings("message_gate_mismatches") == []


def test_the_head_norm_kernels_match_upstreams_norms():
    assert _findings("head_norm_mismatches") == []


def test_every_layout_launches_the_binaries_the_warm_up_compiled():
    assert _findings("launch_key_findings") == []


def test_the_launch_key_check_fails_its_negative_control():
    """Specialized, the block count classes apart (1, a multiple of 16, neither) from the warm-up's."""
    rebuild = (
        "import triton\nfrom halo.kernels import attention_residual\n"
        "attention_residual._residual_fwd_kernel = triton.jit(attention_residual._residual_fwd_kernel.fn)\n"
    )
    findings = _findings("launch_key_findings", rebuild)
    assert findings and all(finding.startswith("_residual_fwd_kernel") for finding in findings), findings
    assert any("rows" in finding for finding in findings), findings


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
