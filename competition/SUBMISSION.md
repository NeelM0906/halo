# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @NeelM0906
- Branch of the public fork that holds the final code: opt-meta
- Writeup: https://huggingface.co/spaces/LordNeel/halo-opt-meta

## What changed and why

A profile of the row on one H200 showed the base GEMMs surrounded by thousands of small kernels: transformers' eager chains for Muse Glimmer's norms, rotary embedding and MLP, two elementwise passes per LoRA projection in PEFT, and AdamWBF16's per-tensor launches (`competition/artifacts/phase1-h200-20261207`).

`halo/models/families/muse_glimmer.py` runs each decoder layer's four `(1 + w)` sandwich norms and its weightless q/k norm on Halo's grouped RMS norm kernel. It also runs the rotary embedding of q and k as one Triton launch each way (`halo/kernels/rotary_embedding.py`, which keeps the eager forward's roundings bit for bit), and the MLP's SiLU product on Halo's fused GLU kernel. All three sit behind `HALO_MUSE_GLIMMER_KERNELS`.

`halo/models/lora_linear.py` adds each LoRA adapter's scaled update to the base output with one in-place cuBLAS `addmm`, and the backward scales inside its two GEMMs; this path sits behind `HALO_LORA_ADDMM`. At a power-of-two scaling, as on this row, its gradients equal PEFT's bit for bit.

`halo/optimizers/adamw_bf16.py` lets AdamWBF16 batch its launches on SM90, as it already did on SM100 and SM103.

Every kernel compiles while the model loads, and upstream's forwards stay the fallback. The kit's batch digest and loss checks passed on every repeat.

## Result

The geometric mean over the row's points goes from 2332.1 to 3000.2 tokens/s/GPU, a gain of 1.2865 (+28.65%), with no point slower. `compare.py run` measured the row on one H200 against base `d1828363`, with 25 steps, 3 interleaved repeats per side and seed 42. All seven checks passed on every repeat. Tokens/s/GPU, base to head:

| Point | Base | Head |
|---|---|---|
| seq 1k, batch 1 | 1645.9 | 1916.0 |
| seq 1k, largest batch that fits (16) | 2553.7 | 3308.5 |
| seq 2k, batch 1 | 2139.1 | 2975.9 |
| seq 2k, largest batch that fits (8) | 2541.6 | 3284.5 |
| seq 4k, batch 1 | 2381.8 | 3129.2 |
| seq 4k, largest batch that fits (5) | 2520.3 | 3238.0 |
| seq 8k, batch 1 | 2455.8 | 3170.2 |
| seq 8k, largest batch that fits (2) | 2478.4 | 3182.5 |
| seq 16k, batch 1 (also the largest batch that fits) | 2443.8 | 3109.3 |

Seq 32k does not fit on one H200 on either side. Peak memory is the same on both sides at every point. The logs, `result.json` and the kit's report are in `competition/artifacts/full-h200-20261208`, at head `762954ec`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

It needs one GPU. On an H200 it took 3.0 minutes at head `762954ec`, from an empty HF cache, with the model download and the data build included (`competition/artifacts/reproduce-h200-20261208`). Its last line starts with `REFERENCE_RESULT`. That line held the same `batch_digests_sha256` on the base commit and on this branch.

## What it builds on

Nothing published by anyone else. The kernels are new in this branch. The norms and the MLP reuse Halo's own grouped RMS norm and fused GLU kernels.

## Limits

The gain is smallest at 1k tokens, batch 1 (1916.0 against 1645.9), where host-side launch overhead still bounds the step.

The Glimmer kernels and the `addmm` path run on CUDA only. Upstream's forward runs in these cases:

- on CPU
- under DTensor weights
- with DoRA or a LoRA bias
- with a merged or disabled adapter
- under a mismatched autocast dtype

At a scaling that is not a power of two, the `addmm` path's gradients differ from PEFT's by rounding. LoRA dropout (0.05 on this row) still runs as PyTorch's dropout kernel.

Nothing was measured on H100, B200, B300 or RTX 6000 PRO, and no other Muse Glimmer row was measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @NeelM0906, 2026-12-07
