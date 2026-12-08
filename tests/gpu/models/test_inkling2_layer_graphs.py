#!/usr/bin/env python
"""Inkling-2-Mini's decoder layers replayed from CUDA graphs (``halo/models/layer_graphs.py``). The tiny model in bf16,
on EP layers at ep1 with LoRA on its attention under reentrant gradient checkpointing, trains three AdamW steps on
packed rows whose document starts move from step to step: every step's loss and LoRA gradients equal, bit for bit,
those of the same steps run eagerly. Each decoder layer keeps one capture per call signature, one per pass on a looped
layer (each pass passes its own cache offset), and a call past ``HALO_LAYER_GRAPH_MAX_TOKENS`` runs eagerly."""

import torch
from peft import LoraConfig, get_peft_model

import halo.models.layer_graphs as layer_graphs
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import install_recompute_scopes
from halo.models.kernel_warmups import warm_registered_kernels
from halo.models.moe.config_fields import require_expert_count
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.parallelism import single_process_ep_config
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
# Past the relative-attention kernel's 128-token tile; each step's packed documents start elsewhere.
STEP_DOCUMENTS = ((300,), (120, 100, 80), (37, 200, 63))
LORA_TARGETS = r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"


def _model():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    model = model.to(DEV, torch.bfloat16)
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    apply_ep_layers(model, single_process_ep_config(require_expert_count(model.config), use_grouped_gemm=True))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    install_recompute_scopes(model)
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=LORA_TARGETS))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.05)
    warm_registered_kernels(model)
    return model.train()


def _decoder_layers(model):
    return model.base_model.model.model.layers


def _train(graphs: bool, documents=STEP_DOCUMENTS) -> tuple[list[torch.Tensor], list[dict], torch.nn.Module]:
    layer_graphs._LAYER_GRAPHS_ENABLED = graphs
    model = _model()
    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-2)
    losses, grads = [], []
    for step, lengths in enumerate(documents):
        generator = torch.Generator(device=DEV).manual_seed(step)
        input_ids = torch.randint(3, model.config.vocab_size, (1, sum(lengths)), device=DEV, generator=generator)
        position_ids = torch.cat([torch.arange(length, device=DEV) for length in lengths]).unsqueeze(0)
        loss = model(input_ids=input_ids, position_ids=position_ids, labels=input_ids, use_cache=False).loss
        loss.backward()
        losses.append(loss.detach().clone())
        grads.append({name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None})
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return losses, grads, model


def check_matches_eager() -> None:
    want_losses, want_grads, _ = _train(graphs=False)
    got_losses, got_grads, model = _train(graphs=True)
    for step, (got, want) in enumerate(zip(got_losses, want_losses, strict=True)):
        assert torch.equal(got, want), f"step {step} loss {got.item()} vs eager {want.item()}"
    for step, (got, want) in enumerate(zip(got_grads, want_grads, strict=True)):
        assert got.keys() == want.keys() and want, sorted(got.keys() ^ want.keys())
        for name, grad in want.items():
            gap = (got[name].float() - grad.float()).abs().max().item()
            assert torch.equal(got[name], grad), f"step {step} {name}: max gap {gap}"
    counts = [len(layer.__dict__.get(layer_graphs._CAPTURES_ATTR, {})) for layer in _decoder_layers(model)]
    config = model.config
    looped = range(config.loop_layer_index_start, config.loop_layer_index_end)
    assert counts == [config.loop_num_passes if index in looped else 1 for index in range(len(counts))], counts
    log(f"graphed steps match eager bitwise; captures per layer {counts}")


def check_past_max_tokens_runs_eagerly() -> None:
    limit = layer_graphs._MAX_TOKENS
    layer_graphs._MAX_TOKENS = 200
    try:
        _, _, model = _train(graphs=True, documents=STEP_DOCUMENTS[:1])
    finally:
        layer_graphs._MAX_TOKENS = limit
    assert not any(layer.__dict__.get(layer_graphs._CAPTURES_ATTR) for layer in _decoder_layers(model))


@gpu_test_main(exact_world_size=1, prefix="inkling2_layer_graphs", partial_state=False)
def run(ctx) -> dict:
    torch.set_float32_matmul_precision("highest")
    register_inkling2_relative_flex()
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "matches_eager", check_matches_eager)
    record_check(checks, "past_max_tokens_runs_eagerly", check_past_max_tokens_runs_eagerly)
    return {"checks": checks}


if __name__ == "__main__":
    run()
