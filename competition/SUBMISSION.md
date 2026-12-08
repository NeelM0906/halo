# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @NeelM0906
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

A profile of the row on one B200 at 4k tokens, batch 1, showed PyTorch's elementwise kernels taking 46% of the GPU time and the GPU idle for 55% of the step. Most of both came from long eager chains in Inkling 2's attention residuals, message gates, expert activation and per-head norms. Each chain now runs as one Triton kernel pair in `halo/kernels/`: the block and message attention residuals (`attention_residual.py`), Mini's message gate (`message_gate.py`), the experts' softcapped SwiGLU as a new `GluCombine` of the shared fused-GLU kernel (`fused_glu.py`), and the L2 clips and RMS norm of the query, key, value and relative-logit heads (`head_norm.py`).

With those in, FlexAttention took 45% of the GPU time at 16k tokens. Its `score_mod` gather of the relative logits ran Mini's attention at 40 to 58 TF/s on an H200. `relative_attention.py` replaces it with a Triton kernel that reads the logits as a band, so one tile's bias is a strided rectangle: the forward loads it beside its keys, and the backward writes its gradient in place without atomics. One forward and backward at 16k drops from 106 ms to 17.6 ms.

`short_convolution.py` runs the static and dynamic short convolutions in one fp32 pass each way and stops every tap at the document start and at padding. `sigmoid_gate.py` runs the attention output gate as one kernel pair between its two projections.

With those in, the GPU still waited on the host at 1k to 8k tokens, batch 1. A reentrant checkpoint runs one layer call's recompute and backward back to back, so `halo/models/layer_graphs.py` captures each decoder-layer call's forward and backward into CUDA graphs that share one memory pool, and replays them: a pass launches one graph where the eager layer launched some 150 kernels. Calls above 8192 tokens stay eager.

Last, the relative-logits band's 1537-column rows sent cuBLAS to its align1 kernels at about a fifth of memory bandwidth, 170 ms a step at 16k tokens. `relative_band.py` writes the band in one Triton kernel and reads only the extent's columns in the backward.

`halo/models/families/inkling2.py` swaps the kernels and graphs in on CUDA and keeps upstream's forwards elsewhere. Every kernel compiles while the model loads, and each one rounds where upstream rounds, so the row's batch digests and loss checks pass on every repeat. A GPU test holds every loss and LoRA gradient of the graphed layers to the eager run's, bit for bit. The kernels hold fewer activations for the backward than upstream does, so peak memory falls at every point but 1k and 2k tokens, batch 1, where the graph pool adds 1.3 and 0.5 GiB.

## Result

The geometric mean over the row's points goes from 2499.2 to 6656.8 tokens/s/GPU, a gain of 2.6635 (+166.35%), with no point slower. `compare.py run` measured the reference row on one H200 against base `db5cca3f`, 25 steps, 3 interleaved repeats per side, seed 42, and all seven checks passed on every repeat. Tokens/s/GPU, base to head:

| Point | Base | Head |
|---|---|---|
| seq 1k, batch 1 | 1343.5 | 3859.1 |
| seq 1k, largest batch that fits (16) | 2708.6 | 8148.7 |
| seq 2k, batch 1 | 2317.5 | 5225.1 |
| seq 2k, largest batch that fits (8) | 2869.2 | 7967.7 |
| seq 4k, batch 1 | 2682.3 | 6492.5 |
| seq 4k, largest batch that fits (5) | 2901.2 | 7872.1 |
| seq 8k, batch 1 | 2747.0 | 6984.6 |
| seq 8k, largest batch that fits (2) | 2815.0 | 7580.5 |
| seq 16k, batch 1 (also the largest batch that fits) | 2612.6 | 7245.2 |

Seq 32k does not fit on one H200 on either side. The logs, `result.json` and the kit's report are in `competition/artifacts/full-h200-20261208-d2fd8977`, at head `d2fd8977`. The full run at head `5f31b832`, before the layer graphs and the band kernel, gained 2.2653 (`competition/artifacts/full-h200-20261208`), and the one at head `8640182e`, before the relative-attention, short-convolution and output-gate kernels, gained 1.4795 (`competition/artifacts/full-h200-20261203`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

It needs one GPU. On an H200 it took 3.5 minutes at head `d2fd8977`, from an empty scratch root and HF cache, the model download included (`competition/artifacts/reproduce-h200-20261208`). Its last line starts with `REFERENCE_RESULT` and holds the same `batch_digests_sha256` on the base commit and on this branch; the full run's `batch_digests` check compared them on every repeat.

## What it builds on

Nothing published by anyone else. The kernels are new in this branch; the softcapped SwiGLU extends Halo's own fused-GLU kernel.

## Limits

The gain is smallest at 2k and 4k tokens, batch 1 (5225.1 against 2317.5, and 6492.5 against 2682.3). The layer graphs run only on one CUDA process under reentrant gradient checkpointing and for calls of at most 8192 tokens, so the largest-batch points past that, 16k tokens and every multi-GPU run keep the eager layers, and their pool raises peak memory at 1k and 2k tokens, batch 1.

The kernels run on CUDA only: on CPU the upstream forwards run, fp32 attention stays on FlexAttention, and cached decoding keeps upstream's short convolutions. The message-gate kernel serves Inkling-2-Mini only. The attention-residual, SwiGLU and head-norm kernels also run on Inkling-2-Small, which GPU parity tests at its widths and Halo's EP and EP+ETP tests on four H200s checked. The relative-attention, short-convolution, output-gate and band kernels and the layer graphs were tested at Mini's widths only, and no reference row of Inkling-2-Small was measured. Nothing was measured on H100, B300 or RTX 6000 PRO, and the full sweep was not run on B200.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @NeelM0906, 2026-12-02
