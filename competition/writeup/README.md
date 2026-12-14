---
title: Fused kernels and addmm LoRA for Muse Glimmer 30B
emoji: ⚡
colorFrom: gray
colorTo: gray
sdk: static
app_file: index.html
pinned: false
short_description: Halo opt-meta, 1.2865x LoRA SFT throughput on one H200
---

# Fused norms, rotary embedding, GLU, single-addmm LoRA and batched AdamWBF16 for Muse Glimmer 30B in Halo

Team lead: @NeelM0906

With this change Halo trains `meta-models/Muse-Glimmer-30B` LoRA SFT 1.2865 times faster on one H200 (+28.65%). The geometric mean over the nine reference-row points that fit goes from 2,332.1 to 3,000.2 tokens per second per GPU. Every point got faster, peak memory stayed identical, and all seven of the competition kit's training-equivalence checks passed on every repeat. The code is on the [`opt-meta` branch of our Halo fork](https://github.com/NeelM0906/halo/tree/opt-meta), in the `opt-meta` track, category `sft-step-time`. The judged numbers are from head `762954ec`, and the code under `halo/` on the branch is identical to it.

## What we did and why

The reference row `muse-glimmer-30b-sft-lora-1gpu` trains a LoRA adapter on `meta-models/Muse-Glimmer-30B` on one H200, with all 728 LoRA tensors active and gradient checkpointing on. We profiled the base commit (`d1828363`) at 4,096 tokens, batch 1, over two steps (`competition/artifacts/phase1-h200-20261207/baseline/summary-4096.log`). The GPU ran 50,902 kernel launches across those two steps (about 25,451 per step) and sat idle for 15.3% of the 3,852 ms window. Three generic PyTorch elementwise kernels took 1,075.0 ms of the 3,263 ms the GPU was busy, 32.9% of total GPU time, across 28,128 launches.

Those launches came from three places around the base GEMMs:

1. Transformers' eager decoder chains for Muse Glimmer's four `(1 + w)` sandwich RMS norms per layer, its weightless query and key RMS norms, its rotary embedding, and its gated MLP SiLU product. Under gradient checkpointing every forward chain also runs again during recompute and in backward.
2. PEFT's LoRA linear forward and backward, which ran two separate elementwise passes per projection to scale and add the adapter update onto the base output.
3. `AdamWBF16`, which stepped one tensor per kernel launch on SM90 (728 launches per optimizer step, 1,456 across the two profiled steps), even though Halo already batched up to 256 tensors per launch on SM100 and SM103.

## Method

All changes sit behind environment variables that default on and fall back cleanly to upstream's forwards on CPU or unsupported layouts. The diff under `halo/`, `tests/` and `agent-docs/` at `762954ec` is 13 files, 1,187 lines added and 12 removed.

- Muse Glimmer decoder kernels (`halo/models/families/muse_glimmer.py`, `HALO_MUSE_GLIMMER_KERNELS`). Each decoder layer's four `(1 + w)` sandwich norms and its weightless q/k norm run on Halo's grouped RMS norm kernel, and the MLP's SiLU product runs on Halo's fused GLU kernel.
- Bit-exact fused rotary embedding (`halo/kernels/rotary_embedding.py`). One Triton kernel launch applies the rotary embedding to both q and k in the forward pass, and one launch computes both gradients in the backward pass. It keeps the eager forward's bf16 roundings bit for bit.
- Single-`addmm` LoRA linear (`halo/models/lora_linear.py`, `HALO_LORA_ADDMM`). Patched onto active LoRA linear modules through `patch_layer_forward`, each adapter adds its scaled update into the base output with one in-place cuBLAS `addmm`, and the backward pass folds the scaling into its two GEMMs. At a power-of-two scaling, as on this reference row, its gradients match PEFT's bit for bit. Multiple active adapters chain on the same fast path.
- Batched SM90 optimizer launches (`halo/optimizers/adamw_bf16.py`). `AdamWBF16` now uses Halo's batched multi-tensor launch on SM90 as well as SM100 and SM103, stepping up to 256 bf16 parameters per launch with identical bits.

Every new kernel compiles while the model loads through Halo's kernel warmup path, so nothing compiles during the measured window. New GPU parity tests (`tests/gpu/kernels/test_muse_glimmer_kernels.py`, `tests/gpu/models/test_lora_linear_addmm.py`) and updated CPU optimizer tests (`tests/cpu/optimizers/test_adamw_bf16_fused_launch.py`) verify forward outputs and gradients against upstream's eager paths.

## Results

We measured with the competition kit: `compare.py run` of `muse-glimmer-30b-sft-lora-1gpu` against Halo commit `d18283633f24`, on one H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Each point is the median of 3 interleaved repeats per side after one discarded warm-up launch per side, 25 steps each, seed 42.

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup | Peak GiB, base → head |
|---|---|---|---|---|
| seq 1k, batch 1 | 1,645.9 | 1,916.0 | 1.164 | 61.1 → 61.1 |
| seq 1k, batch 16 (largest) | 2,553.7 | 3,308.5 | 1.296 | 111.8 → 111.8 |
| seq 2k, batch 1 | 2,139.1 | 2,975.9 | 1.391 | 64.4 → 64.4 |
| seq 2k, batch 8 (largest) | 2,541.6 | 3,284.5 | 1.292 | 111.8 → 111.8 |
| seq 4k, batch 1 | 2,381.8 | 3,129.2 | 1.314 | 71.2 → 71.2 |
| seq 4k, batch 5 (largest) | 2,520.3 | 3,238.0 | 1.285 | 125.3 → 125.3 |
| seq 8k, batch 1 | 2,455.8 | 3,170.2 | 1.291 | 84.7 → 84.7 |
| seq 8k, batch 2 (largest) | 2,478.4 | 3,182.5 | 1.284 | 111.8 → 111.8 |
| seq 16k, batch 1 (also the largest) | 2,443.8 | 3,109.3 | 1.272 | 111.8 → 111.8 |
| seq 32k | does not fit | does not fit | – | – |

All nine fitting speedups are outside their point's noise margin, and their geometric mean is 1.2865 (+28.65%). All seven checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) passed on every repeat, and every optimizer step updated all 728 parameters on both sides. The full logs, `result.json` and the kit's report are in `competition/artifacts/full-h200-20261208`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Run it from the root of a clean checkout in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, on one H200, once on base commit `d18283633f241412d888c2d9a3c3858698be38bd` and once on the `opt-meta` branch. Each run prints a `REFERENCE_RESULT` line holding `batch_digests_sha256: b9797a680eb998c6...`. From an empty HF cache with the model download and data build included, head `762954ec` finished in 3.0 minutes (118.4 s inside `compare.py measure`, 3,184.0 tokens/s/GPU vs 2,413.7 on the base commit in the same job; `competition/artifacts/reproduce-h200-20261208`).

## Models, data and software

- Model: `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`, as pinned by the reference row.
- Data: `HuggingFaceH4/ultrachat_200k`, split `train_sft`, revision `8049631c405ae6576f93f445c6b8166f76f5505a`, as pinned by `examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml`.
- Software: Halo 1.3.0 at competition commit `d18283633f24`, in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- Reused work: none from outside Halo. The rotary kernel and single-`addmm` LoRA path are new in this branch; the norms and MLP reuse Halo's own grouped RMS norm and fused GLU kernels.

## Limitations

- Seq 32k does not fit on one H200 on either side, so it has no number.
- The gain is smallest at 1k tokens, batch 1 (1.164), where host-side launch overhead still bounds the step.
- Peak allocated memory is unchanged at every point.
- The Glimmer kernels and the `addmm` path run on CUDA only. Upstream's forward runs on CPU, under DTensor weights, with DoRA, a LoRA bias, a merged or disabled adapter, or a mismatched autocast dtype.
- At a LoRA scaling that is not a power of two, the `addmm` path's gradients differ from PEFT's by floating-point rounding.
- LoRA dropout (0.05 on this row) still runs as PyTorch's dropout kernel.
- Nothing was measured on H100, B200, B300 or RTX 6000 PRO, and no other Muse Glimmer reference row was measured.

## Platforms used

- **Hugging Face Jobs** (`h200` flavor, one NVIDIA H200 per job) ran every profile, GPU parity test, preview, full 12-point `compare.py run` and cold reproduce verification through `scripts/opt_meta/hf_jobs.py` in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- **Hugging Face Storage Bucket** (`LordNeel/halo-runs`) stored job logs, traces and benchmark reports synced back into `competition/artifacts/`.
- **Claude Code** (`claude-opus-5-5`) wrote the code, ran the jobs and drafted the branch documentation. The redacted session log is committed at `competition/trajectories/opt-meta-trajectories.tar.gz`.

No partner platform was used (`partner_tracks: []`).

