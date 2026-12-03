#!/usr/bin/env python
"""Export an Inkling-2-Mini attention LoRA saved by Halo as the adapter directory upstream vLLM's Inkling 2 build
(``vllm/vllm-openai:inkling-2-mini``) loads with ``--enable-lora``: the release's module names (``wq_du``,
``wk_dv``, ``wv_dv``, ``wr_du``, ``wo_ud``) and the scaling folded into B, written by the same Halo code as
``halo run export-engine-adapter``. That tool refuses Mini, since no engine image Halo pins serves its adapters; this
script runs every check of it but the engine registry's. Runs in the Halo image.

    python scripts/environments/mference_assistant/export_inkling_adapter.py <run>/checkpoint-<step> <output dir>
"""

import argparse
import logging
from pathlib import Path

from halo.checkpoint.adapters import (
    find_adapter_weight_file,
    is_expert_lora_key,
    read_adapter_config,
    read_adapter_file,
)
from halo.checkpoint.reading import checkpoint_module_paths, reject_partial_checkpoint
from halo.checkpoint.tools.adapter_merge import load_base_for_adapter
from halo.model_loading.lazy_safetensors.meta_shell import instantiate_on_meta
from halo.model_loading.model_preparation import resolve_auto_model_class, resolve_build_config
from halo.trainers.grpo.rollout.adapter_sync import (
    build_adapter_serving,
    build_engine_adapter,
    hub_spellings_absent_from_checkpoint,
)
from halo.weight_sync.adapter_directory import publish_adapter_directory

logger = logging.getLogger(__name__)

MODEL_TYPE = "inkling2_loop"


def export(adapter_dir: str, output_dir: str) -> Path:
    """Writes ``output_dir`` and returns it. Raises before any write for an existing ``output_dir``, a base other than
    Inkling-2-Mini, expert or whole-tensor adapters (vLLM's quantized experts take no LoRA), and a module whose
    release spelling the base checkpoint stores no tensor under."""
    reject_partial_checkpoint(adapter_dir)
    output = Path(output_dir).absolute()
    if output.exists():
        raise FileExistsError(f"{output} exists; name a new output directory")
    config = read_adapter_config(adapter_dir)
    base_path = config["base_model_name_or_path"]

    def build_base(path: str, *, excuse_task_head: bool):
        build_config = resolve_build_config(path, revision=None, trust_remote_code=False)
        auto_class = resolve_auto_model_class(build_config, text_only=False)
        return instantiate_on_meta(path, auto_class, build_config, trust_remote_code=False, config_only=True)

    base = load_base_for_adapter(adapter_dir, base_path, build_base, excuse_task_head=True, log=logger.info).model
    if base.config.model_type != MODEL_TYPE:
        raise ValueError(f"{base_path} is a {base.config.model_type!r} model; this export serves {MODEL_TYPE} only")
    tensors = read_adapter_file(find_adapter_weight_file(adapter_dir))
    refused = sorted(key for key in tensors if is_expert_lora_key(key) or ".lora_" not in key)
    if refused:
        raise ValueError(
            f"{adapter_dir} holds {len(refused)} tensor(s) vLLM's NVFP4/MXFP8 Mini serves no adapter for "
            f"(e.g. {refused[0]}): train LoRA on the text attention alone"
        )
    modules = sorted({key.rpartition(".lora_")[0] for key in tensors})
    stored = checkpoint_module_paths(base_path, revision=None)
    if stored is None:
        raise ValueError(f"{base_path}'s safetensors cannot be read from here, so the names cannot be checked")
    unheld = hub_spellings_absent_from_checkpoint(base, modules, stored)
    if unheld:
        name, path = next(iter(unheld.items()))
        raise ValueError(
            f"{len(unheld)} module(s) have no tensor in {base_path} under their spelling: {name} -> {path}"
        )
    wire, engine_config = build_engine_adapter(base, build_adapter_serving(config, modules), tensors, {})
    published = publish_adapter_directory(output.parent, output.name, wire, engine_config)
    logger.info("Wrote %d adapter tensors to %s", len(wire), published)
    return published


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a Halo Inkling-2-Mini LoRA for vLLM's Inkling 2 build.")
    parser.add_argument("adapter_dir", help="A Halo checkpoint directory holding adapter_model.safetensors.")
    parser.add_argument("output_dir", help="The adapter directory to write; must not exist.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    published = export(args.adapter_dir, args.output_dir)
    for key in sorted(read_adapter_file(find_adapter_weight_file(str(published))))[:6]:
        print(key)


if __name__ == "__main__":
    main()
