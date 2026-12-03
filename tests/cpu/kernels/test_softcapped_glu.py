#!/usr/bin/env python
"""Inkling 2's softcapped SwiGLU on the fused GLU combine: the combine's eager form is ``Inkling2SoftcappedSwiGLU`` bit
for bit at every input dtype, and the EP layers of both Inkling 2 families latch it at their config's caps. The Triton
body is `tests/gpu/kernels/test_fused_glu.py`'s."""

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling

from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels.fused_glu import GluCombine
from tests.common.ep_reference import ep_layers
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

GATE_SOFTCAP, UP_SOFTCAP = 4.0, 25.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_the_eager_combine_is_the_upstream_activation(dtype):
    config = inkling2_modeling.Inkling2TextConfig(mlp_gate_softcap=GATE_SOFTCAP, mlp_up_softcap=UP_SOFTCAP)
    activation = inkling2_modeling.Inkling2SoftcappedSwiGLU(config)
    # Both tails of both caps, the sigmoid's saturation, zero and near-zero.
    values = torch.tensor([-200.0, -30.0, -8.0, -1.0, -1e-3, 0.0, 1e-3, 1.0, 8.0, 30.0, 200.0], dtype=dtype)
    gate, up = values.repeat_interleave(values.numel()), values.repeat(values.numel())
    combine = GluCombine.softcapped_silu(GATE_SOFTCAP, UP_SOFTCAP)
    assert torch.equal(combine(gate, up), activation(gate, up))
    assert torch.equal(combine.packed(torch.stack([gate, up], dim=-1)), activation(gate, up)[:, None])


@pytest.mark.parametrize("family", ["inkling2_text", "inkling2_loop_text"])
def test_both_families_latch_the_softcapped_combine(family):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    caps = (model.config.mlp_gate_softcap, model.config.mlp_up_softcap)
    layers = ep_layers(apply_ep_layers(model, single_process_ep_config()))
    assert layers
    for layer in layers:
        assert layer._fused_glu_mul == GluCombine.softcapped_silu(*caps)
        assert layer._glu_combine_name() == "softcapped_silu"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
