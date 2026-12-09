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

A profile at 16k tokens on one H200 then pointed at the matmuls around the kernels. torch's CUTLASS grouped GEMM read Mini's expert weights at about 2.6 TB/s, so `halo/kernels/grouped_mm.py` gains a Triton grouped GEMM for SM90 that counts each expert's row tiles from the device offsets. It runs the expert forward and input gradient 1.2 to 1.4x faster up to 16,384 routed rows; torch's kernel keeps the weight gradient and every larger or narrower call. The LM head's 200,058 rows are not a multiple of 8, which sent cuBLAS to a 2-element-aligned kernel: `halo/models/aligned_head.py` runs the head as one GEMM over its first 200,056 rows and one over the last 2, into logit rows padded to a multiple of 8, and the head drops from 55 ms to 22 ms each way at 16k tokens. `halo/kernels/softcap.py` caps the logits in one Triton pass each way instead of upstream's three fp32 passes, and its backward reads the logits before the cap, since Liger's cross-entropy writes its gradient into the capped ones. The relative-attention key/value gradient now scores keys against queries, so no tile is transposed in registers, at 32-query tiles. Two ports from my opt-gemma and opt-meta branches round it out: AdamWBF16 steps up to 256 tensors per launch on SM90, where the LoRA step paid 240 launches, and each LoRA adapter adds its scaled update inside one `addmm` on the base output (`halo/models/lora_linear.py`), with gradients equal to PEFT's bit for bit at the row's power-of-two scaling.

`halo/models/families/inkling2.py` swaps the kernels and graphs in on CUDA and keeps upstream's forwards elsewhere. Every kernel compiles while the model loads, and each one rounds where upstream rounds, so the row's batch digests and loss checks pass on every repeat. A GPU test holds every loss and LoRA gradient of the graphed layers to the eager run's, bit for bit. The kernels hold fewer activations for the backward than upstream does, so peak memory falls at every point but 1k and 2k tokens, batch 1, where the graph pool adds 1.3 and 0.5 GiB.

## Result

The geometric mean over the row's points goes from 2490.9 to 7244.7 tokens/s/GPU, a gain of 2.9085 (+190.85%), with no point slower. `compare.py run` measured the reference row on one H200 against base `db5cca3f`, 25 steps, 3 interleaved repeats per side, seed 42, and all seven checks passed on every repeat. Tokens/s/GPU, base to head:

| Point | Base | Head |
|---|---|---|
| seq 1k, batch 1 | 1289.1 | 4615.5 |
| seq 1k, largest batch that fits (16) | 2706.5 | 8671.2 |
| seq 2k, batch 1 | 2342.6 | 6214.6 |
| seq 2k, largest batch that fits (8) | 2869.5 | 8448.5 |
| seq 4k, batch 1 | 2681.5 | 6862.7 |
| seq 4k, largest batch that fits (5) | 2902.4 | 8329.2 |
| seq 8k, batch 1 | 2747.1 | 7404.9 |
| seq 8k, largest batch that fits (2) | 2816.5 | 8044.7 |
| seq 16k, batch 1 (also the largest batch that fits) | 2613.8 | 7683.4 |

Seq 32k does not fit on one H200 on either side. The logs, `result.json` and the kit's report are in `competition/artifacts/full-h200-20261208-6fb868a9`, at head `6fb868a9`. The full run at head `d2fd8977`, before the grouped GEMM, aligned head, softcap kernel, key/value-gradient tiles, SM90 AdamWBF16 launches and LoRA `addmm`, gained 2.6635 (`competition/artifacts/full-h200-20261208-d2fd8977`). The one at head `5f31b832`, before the layer graphs and the band kernel, gained 2.2653 (`competition/artifacts/full-h200-20261208`), and the one at head `8640182e`, before the relative-attention, short-convolution and output-gate kernels, gained 1.4795 (`competition/artifacts/full-h200-20261203`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

It needs one GPU. On an H200 it took 2.8 minutes at head `6fb868a9`, from an empty scratch root and HF cache, the model download included (`competition/artifacts/reproduce-h200-20261208-6fb868a9`). Its last line starts with `REFERENCE_RESULT` and holds the same `batch_digests_sha256` on the base commit and on this branch; the full run's `batch_digests` check compared them on every repeat.

## What it builds on

Nothing published by anyone else. The kernels are new in this branch; the softcapped SwiGLU extends Halo's own fused-GLU kernel, and the SM90 AdamWBF16 launches and the LoRA `addmm` are ported from my own opt-gemma and opt-meta branches.

## Limits

The gain is smallest at 4k and 2k tokens, batch 1 (2.559 and 2.653). The layer graphs run only on one CUDA process under reentrant gradient checkpointing and for calls of at most 8192 tokens, so the largest-batch points past that, 16k tokens and every multi-GPU run keep the eager layers, and their pool raises peak memory at 1k and 2k tokens, batch 1. The Triton grouped GEMM runs on SM90 only, for bf16 calls of at most 16,384 routed rows, and was timed on H200 only. The aligned head serves a bias-free `nn.Linear` head with a plain weight, so a sharded (FSDP2 or TP) head runs `nn.Linear`.

The kernels run on CUDA only: on CPU the upstream forwards run, fp32 attention stays on FlexAttention, and cached decoding keeps upstream's short convolutions. The message-gate kernel serves Inkling-2-Mini only. The attention-residual, SwiGLU and head-norm kernels also run on Inkling-2-Small, which GPU parity tests at its widths and Halo's EP and EP+ETP tests on four H200s checked. The relative-attention, short-convolution, output-gate, band and softcap kernels, the grouped GEMM and the layer graphs were tested at Mini's widths only, and no reference row of Inkling-2-Small was measured. Nothing was measured on H100, B300 or RTX 6000 PRO, and the full 12-point sweep was not run on B200.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @NeelM0906, 2026-12-02
