# Making Muse-Glimmer-30B LoRA SFT 1.29x faster in Halo

Team lead: @NeelM0906

Track: `opt-meta` (`meta-models/Muse-Glimmer-30B`, category `sft-step-time`, reference row `muse-glimmer-30b-sft-lora-1gpu`). Partner tracks: none. Code is on the `opt-meta` branch of our Halo fork (`https://github.com/NeelM0906/halo/tree/opt-meta`). Judged numbers are from head `762954ec` (code under `halo/` is identical).

## Overview

The goal on `opt-meta` was to speed up single-GPU LoRA SFT of `meta-models/Muse-Glimmer-30B` on H200 in Halo without changing training math or peak memory.

On the default Halo base commit (`d1828363`), the reference row `muse-glimmer-30b-sft-lora-1gpu` averaged 2,332.1 tokens/s/GPU across the 9 fitting points. Profiling two steps at 4k batch 1 (`competition/artifacts/phase1-h200-20261207/baseline/summary-4096.log`) showed why: the GPU executed 50,902 kernel launches in just 2 steps (~25,451 per step) and sat idle 15.3% of the 3,852 ms window. Three generic PyTorch elementwise kernels burned 1,075.0 ms out of 3,263 ms busy time (32.9% of all GPU time across 28,128 launches), and `AdamWBF16` launched 728 separate kernels per optimizer step.

With our fused kernels, single-`addmm` LoRA path, and batched SM90 optimizer launches, geometric mean throughput rises from 2,332.1 -> 3,000.2 tokens/s/GPU — a **1.2865x (+28.65%)** speedup. Every point got faster (1.164x to 1.391x), peak memory stayed unchanged, and all 7 training-equivalence checks passed on every repeat.

## Methods

Every optimization defaults on behind an environment variable, warms up at model load (zero mid-run compile), and falls back cleanly to upstream eager forwards on CPU or unsupported layouts. Diff under `halo/`, `tests/`, and `agent-docs/` is 13 files (+1,187 / -12 lines).

1. **Fused Muse Glimmer decoder norms and MLP (`halo/models/families/muse_glimmer.py`, `HALO_MUSE_GLIMMER_KERNELS`):** Upstream Transformers executes Muse Glimmer's four `(1 + w)` sandwich norms per layer, weightless q/k norms, and gated MLP SiLU product as chains of eager PyTorch ops — which run three times per step under gradient checkpointing (forward, recompute, backward). We routed all four sandwich norms and the weightless q/k norm to Halo's grouped RMS norm kernel, and the MLP SiLU product to Halo's fused GLU kernel.
2. **Bit-exact fused Triton rotary embedding (`halo/kernels/rotary_embedding.py`):** Replaced eager q/k rotary ops with one Triton launch for forward and one launch for backward, preserving the eager forward's exact bf16 rounding points bit for bit.
3. **Single-`addmm` LoRA linear (`halo/models/lora_linear.py`, `HALO_LORA_ADDMM`):** PEFT's default LoRA linear runs two extra elementwise passes per projection to scale and add the adapter output onto the base GEMM output. Patched via `patch_layer_forward`, our path folds the scaled adapter update directly into the base output with one in-place cuBLAS `addmm` and folds scaling into the backward's two GEMMs. At a power-of-two scaling (as on this row), gradients equal PEFT bit for bit, and multiple active adapters chain on the same fast path.
4. **Batched SM90 `AdamWBF16` (`halo/optimizers/adamw_bf16.py`):** Halo already batched up to 256 bf16 parameter updates per launch on SM100 and SM103, but fell back to 1 launch per tensor (728 launches/step) on SM90. We enabled the exact same bit-identical batched launch on SM90.

All new paths are covered by GPU parity tests (`tests/gpu/kernels/test_muse_glimmer_kernels.py`, `tests/gpu/models/test_lora_linear_addmm.py`) and CPU optimizer tests (`tests/cpu/optimizers/test_adamw_bf16_fused_launch.py`).

## Results

Measured with `compare.py run muse-glimmer-30b-sft-lora-1gpu` against base `d18283633f24` on 1x H200 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`), 25 steps, 3 interleaved repeats per side, seed 42:

| Point | Base tok/s/GPU | Head tok/s/GPU | Speedup | Peak GiB (base -> head) |
|---|---|---|---|---|
| seq 1k, batch 1 | 1,645.9 | 1,916.0 | 1.164 | 61.1 -> 61.1 |
| seq 1k, batch 16 (largest) | 2,553.7 | 3,308.5 | 1.296 | 111.8 -> 111.8 |
| seq 2k, batch 1 | 2,139.1 | 2,975.9 | 1.391 | 64.4 -> 64.4 |
| seq 2k, batch 8 (largest) | 2,541.6 | 3,284.5 | 1.292 | 111.8 -> 111.8 |
| seq 4k, batch 1 | 2,381.8 | 3,129.2 | 1.314 | 71.2 -> 71.2 |
| seq 4k, batch 5 (largest) | 2,520.3 | 3,238.0 | 1.285 | 125.3 -> 125.3 |
| seq 8k, batch 1 | 2,455.8 | 3,170.2 | 1.291 | 84.7 -> 84.7 |
| seq 8k, batch 2 (largest) | 2,478.4 | 3,182.5 | 1.284 | 111.8 -> 111.8 |
| seq 16k, batch 1 (largest) | 2,443.8 | 3,109.3 | 1.272 | 111.8 -> 111.8 |
| seq 32k | OOM | OOM | — | — |

All 9 speedups are outside noise (geomean **1.2865x / +28.65%**), all 7 kit checks passed on every repeat, and every optimizer step updated all 728 parameters on both sides. Full artifacts are in `competition/artifacts/full-h200-20261208`.

## Limitations

- Seq 32k OOMs on 1x H200 on both base and head.
- Smallest gain is at 1k batch 1 (1.164x), where host launch overhead still bounds the step.
- Peak memory is unchanged across all points.
- Fast paths run on CUDA only; CPU, DTensor weights, DoRA, LoRA bias, merged/disabled adapters, and mismatched autocast dtypes fall back to upstream forwards.
- Non-power-of-two LoRA scalings differ from PEFT gradients by floating-point rounding. LoRA dropout (`0.05` on this row) still runs PyTorch's dropout kernel.
- Tested on 1x H200 only (no H100/B200/B300/RTX 6000 PRO measurements, no other Muse Glimmer rows).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Run from a clean checkout in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 1x H200 on base `d18283633f241412d888c2d9a3c3858698be38bd` and `opt-meta`. Cold from an empty HF cache (model download + data build included), head `762954ec` took **3.0 minutes** (118.4 s inside `compare.py measure`, 3,184.0 vs 2,413.7 tok/s/GPU on base), both printing identical `batch_digests_sha256` (`b9797a680eb998c6...`; `competition/artifacts/reproduce-h200-20261208`).

## Models, data and software

- `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`.
- `HuggingFaceH4/ultrachat_200k` (`train_sft`), revision `8049631c405ae6576f93f445c6b8166f76f5505a`.
- Halo 1.3.0 (`d18283633f24`), image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- Reused work: none outside Halo (norms and MLP reuse Halo's own grouped RMS norm and fused GLU kernels).

## Platforms used

- **Hugging Face Jobs** (`h200` flavor, 1x H200 per job) ran every profile, GPU parity test, preview, full 12-point `compare.py run`, and cold reproduce verification via `scripts/opt_meta/hf_jobs.py`.
- **Hugging Face Storage Bucket** (`LordNeel/halo-runs`) held job outputs synced into `competition/artifacts/`.
- **Claude Code** (`claude-opus-5-5`) wrote the code and ran the jobs; redacted session logs are committed at `competition/trajectories/opt-meta-trajectories.tar.gz`.

No partner platform was used (`partner_tracks: []`).
