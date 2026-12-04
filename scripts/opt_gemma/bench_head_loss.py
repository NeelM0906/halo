"""Gemma 4's head and loss alone on one GPU: the path ``Gemma4ForConditionalGeneration`` runs in training (bf16
logits, the softcap in bf16, the fp32 upcast and Liger's cross-entropy through ``loss_utils``) against Liger's fused
linear cross-entropy with the softcap in the kernel, over a sweep of its chunk budget and gradient accumulation dtype. Prints forward+backward milliseconds, the peak memory above the
inputs, and how far each loss and gradient sits from an fp32 reference. Reads the release's tied embedding as the
head weight."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from safetensors import safe_open
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.cross_entropy import patch_loss_utils_cross_entropy

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
EMBEDDING_KEY = "model.language_model.embed_tokens.weight"
SOFTCAP = 30.0
GIB = 1024**3


def _head_weight() -> torch.Tensor:
    """Downloads the index and the one shard holding the embedding."""
    index = hf_hub_download(MODEL, "model.safetensors.index.json", revision=REVISION)
    shard = json.loads(Path(index).read_text())["weight_map"][EMBEDDING_KEY]
    with safe_open(hf_hub_download(MODEL, shard, revision=REVISION), framework="pt", device="cuda") as handle:
        return handle.get_tensor(EMBEDDING_KEY).to(torch.bfloat16)


def _shifted(labels: torch.Tensor) -> torch.Tensor:
    return F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:].reshape(-1)


def eager_loss(hidden, weight, labels, items):
    logits = F.linear(hidden, weight)
    logits = logits / SOFTCAP
    logits = torch.tanh(logits)
    logits = logits * SOFTCAP
    return ForCausalLMLoss(logits, labels, weight.shape[0], num_items_in_batch=items)


def fused_loss(chunk_mem_const: int, accum_dtype: torch.dtype | None):
    def loss_fn(hidden, weight, labels, items):
        loss = liger_fused_linear_cross_entropy(
            hidden.reshape(-1, hidden.shape[-1]),
            weight,
            _shifted(labels),
            ignore_index=LABEL_IGNORE_INDEX,
            reduction="sum",
            softcap=SOFTCAP,
            accum_dtype=accum_dtype,
            chunk_mem_const=chunk_mem_const,
        )
        return loss / items

    return loss_fn


def reference_loss(hidden, weight, labels, items):
    logits = torch.tanh(F.linear(hidden.float(), weight.float()) / SOFTCAP) * SOFTCAP
    flat = logits.view(-1, logits.shape[-1])
    return F.cross_entropy(flat, _shifted(labels), ignore_index=LABEL_IGNORE_INDEX, reduction="sum") / items


def _run(fn, hidden, weight, labels, items, repeats):
    h = hidden.detach().requires_grad_()
    w = weight.detach().requires_grad_()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    loss = fn(h, w, labels, items)
    loss.backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    result = (loss.detach().float(), h.grad.float(), w.grad.float())
    times = []
    for _ in range(repeats):
        h.grad = w.grad = None
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn(h, w, labels, items).backward()
        stop.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(stop))
    return result, sorted(times)[len(times) // 2] if times else None, peak


def _distance(value, reference):
    loss, dh, dw = value
    ref_loss, ref_dh, ref_dw = reference
    return {
        "loss": loss.item(),
        "loss_abs_err": abs(loss.item() - ref_loss.item()),
        "dh_rel_err": ((dh - ref_dh).norm() / ref_dh.norm()).item(),
        "dw_rel_err": ((dw - ref_dw).norm() / ref_dw.norm()).item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seq", type=int, action="append", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--reference-max-seq", type=int, default=8192)
    parser.add_argument("--chunk-mem-const", type=int, action="append", default=[], help="default: 1")
    parser.add_argument("--accum", choices=("fp32", "param"), action="append", default=[], help="default: fp32")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    patch_loss_utils_cross_entropy()
    torch.manual_seed(0)
    weight = _head_weight()
    hidden_size = weight.shape[1]
    rows = []
    for seq in args.seq:
        # The final norm's output scale: unit RMS per row, as Gemma4RMSNorm emits before its weight.
        hidden = torch.randn(1, seq, hidden_size, device="cuda", dtype=torch.bfloat16)
        labels = torch.randint(0, weight.shape[0], (1, seq), device="cuda")
        labels[:, : seq // 4] = LABEL_IGNORE_INDEX
        items = (_shifted(labels) != LABEL_IGNORE_INDEX).sum()
        reference = None
        if seq <= args.reference_max_seq:
            reference, _, _ = _run(reference_loss, hidden, weight, labels, items, 0)
            reference = tuple(t.cpu() for t in reference)
            torch.cuda.empty_cache()
        eager, eager_ms, eager_peak = _run(eager_loss, hidden, weight, labels, items, args.repeats)
        torch.cuda.empty_cache()
        row = {"seq": seq, "eager_ms": round(eager_ms, 3), "eager_peak_gib": round(eager_peak / GIB, 3)}
        if reference is not None:
            row["eager_vs_fp32"] = _distance(tuple(t.cpu() for t in eager), reference)
        row["fused"] = []
        for chunk_mem_const in args.chunk_mem_const or [1]:
            for accum in args.accum or ["fp32"]:
                loss_fn = fused_loss(chunk_mem_const, torch.float32 if accum == "fp32" else None)
                fused, fused_ms, fused_peak = _run(loss_fn, hidden, weight, labels, items, args.repeats)
                torch.cuda.empty_cache()
                entry = {
                    "chunk_mem_const": chunk_mem_const,
                    "accum": accum,
                    "ms": round(fused_ms, 3),
                    "peak_gib": round(fused_peak / GIB, 3),
                    "loss_abs_vs_eager": abs(eager[0].item() - fused[0].item()),
                }
                if reference is not None:
                    entry["vs_fp32"] = _distance(tuple(t.cpu() for t in fused), reference)
                row["fused"].append(entry)
                print(json.dumps({"seq": seq, **entry}), flush=True)
                del fused
                torch.cuda.empty_cache()
        print(json.dumps({k: v for k, v in row.items() if k != "fused"}), flush=True)
        rows.append(row)
        del eager, hidden, labels, reference
        torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
