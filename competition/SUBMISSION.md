# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- X post: https://x.com/LeeNArtim/status/2132329892725370939
- Team lead: @NeelM0906
- Branch of the public fork that holds the final code: opt-inkling
- Writeup: https://huggingface.co/spaces/LordNeel/halo-opt-inkling

## What changed and why

A profile at 4k tokens, batch 1, showed elementwise kernels taking 46% of the GPU time and the GPU idle for 55% of the step, mostly from eager chains in the attention residuals, message gate, expert SwiGLU and head norms. Each chain is now one Triton kernel pair in `halo/kernels/`.

FlexAttention then took 45% of the GPU time at 16k tokens, at 40 to 58 TF/s. `relative_attention.py` replaces it with a Triton kernel that reads the relative logits as a band, a strided rectangle per tile that the backward writes in place without atomics: a forward and backward at 16k goes from 106 ms to 17.6 ms.

The op builds the band itself and never zero-fills its gradient. Its rows are 1537 columns, an odd stride, so each `relative_band.py` program takes the rows of one residue mod 8 and moves 16-byte vectors (0.79 to 0.44 ms at 16k). The key/value backward launches its longest key tiles first (9.37 to 8.13 ms on a full layer at 16k). At 1k tokens, batch 1, it gives each query head its own program (0.188 to 0.138 ms).

`halo/models/layer_graphs.py` captures each decoder-layer call of at most 8192 tokens into CUDA graphs, so a pass launches one graph where the eager layer launched some 150 kernels. On SM90 a Triton grouped GEMM runs the experts 1.2 to 1.4x faster up to 16,384 routed rows, and a persistent TMA kernel 1.05 to 1.16x faster at 32,768. The 200,058-row LM head runs as two aligned GEMMs (55 ms to 22 ms each way at 16k). Short convolutions, the output gate and the logit softcap are one kernel each way, AdamWBF16 steps up to 256 tensors per launch, and LoRA adds its update in one `addmm`.

Every kernel compiles while the model loads, rounds where upstream rounds and has a GPU test against fp64.

## Result

The geometric mean goes from 2491.2 to 7440.6 tokens/s/GPU, a gain of 2.9867 (+198.67%), no point slower. `compare.py run` measured the row on one H200 against base `db5cca3f`: 25 steps, 3 interleaved repeats per side, seed 42, all seven checks passed on every repeat.

| Point | Base | Head |
|---|---|---|
| seq 1k, batch 1 | 1328.7 | 4719.2 |
| seq 1k, largest batch (16) | 2708.0 | 8853.8 |
| seq 2k, batch 1 | 2284.7 | 6300.1 |
| seq 2k, largest batch (8) | 2867.7 | 8633.6 |
| seq 4k, batch 1 | 2681.6 | 7235.8 |
| seq 4k, largest batch (5) | 2899.3 | 8534.7 |
| seq 8k, batch 1 | 2742.3 | 7666.6 |
| seq 8k, largest batch (2) | 2816.1 | 8242.8 |
| seq 16k, batch 1 (also largest) | 2611.3 | 7881.0 |

Seq 32k fits on neither side. Logs are in `competition/artifacts/full-h200-20261210-26e98d87`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

One GPU; on an H200 it took 3.0 minutes from an empty scratch root and HF cache (`competition/artifacts/reproduce-h200-20261210-26e98d87`), with the same `batch_digests_sha256` on the base and on this branch.

## What it builds on

Nothing published by anyone else; the AdamWBF16 launches and LoRA `addmm` come from my opt-gemma and opt-meta branches.

## Limits

The gain is smallest at 4k and 2k tokens, batch 1 (2.698 and 2.758), and the graph pool adds 1.3 and 0.5 GiB at 1k and 2k, batch 1. The layer graphs need one CUDA process under reentrant checkpointing, the grouped GEMMs need SM90, and the kernels need CUDA; elsewhere upstream's forwards run. Kernels were tested at Mini's widths, and nothing was measured on H100, B300 or RTX 6000 PRO.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @NeelM0906, 2026-12-02
