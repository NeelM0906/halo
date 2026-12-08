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

`halo/models/families/inkling2.py` swaps the kernels in on CUDA and keeps upstream's forwards elsewhere. Every kernel compiles while the model loads, and each one rounds where upstream rounds, so the row's batch digests and loss checks pass on every repeat. The kernels hold fewer activations for the backward than upstream does, so peak memory falls at every point too.

## Result

The geometric mean over the row's points goes from 2444.6 to 5537.6 tokens/s/GPU, a gain of 2.2653 (+126.53%), with no point slower. `compare.py run` measured the reference row on one H200 against base `db5cca3f`, 25 steps, 3 interleaved repeats per side, seed 42, and all seven checks passed on every repeat. Tokens/s/GPU, base to head:

| Point | Base | Head |
|---|---|---|
| seq 1k, batch 1 | 1162.8 | 1532.2 |
| seq 1k, largest batch that fits (16) | 2705.6 | 7918.5 |
| seq 2k, batch 1 | 2195.3 | 3183.3 |
| seq 2k, largest batch that fits (8) | 2869.9 | 7734.4 |
| seq 4k, batch 1 | 2683.8 | 5870.0 |
| seq 4k, largest batch that fits (5) | 2902.4 | 7664.2 |
| seq 8k, batch 1 | 2742.6 | 6913.2 |
| seq 8k, largest batch that fits (2) | 2815.4 | 7431.0 |
| seq 16k, batch 1 (also the largest batch that fits) | 2615.1 | 7092.4 |

Seq 32k does not fit on one H200 on either side. The logs, `result.json` and the kit's report are in `competition/artifacts/full-h200-20261208`, at head `5f31b832`. An earlier full run at head `8640182e`, before the relative-attention, short-convolution and output-gate kernels, gained 1.4795 (`competition/artifacts/full-h200-20261203`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

It needs one GPU. On an H200 it took 3.2 minutes at head `8640182e`, from an empty scratch root and HF cache, the model download included (`competition/artifacts/reproduce-h200-20261203`). Its last line starts with `REFERENCE_RESULT` and holds the same `batch_digests_sha256` on the base commit and on this branch; the full run's `batch_digests` check compared them on every repeat.

## What it builds on

Nothing published by anyone else. The kernels are new in this branch; the softcapped SwiGLU extends Halo's own fused-GLU kernel.

## Limits

The gain is smallest at 1k and 2k tokens, batch 1 (1532.2 against 1162.8, and 3183.3 against 2195.3), where host-side launch overhead still bounds the step.

The kernels run on CUDA only: on CPU the upstream forwards run, fp32 attention stays on FlexAttention, and cached decoding keeps upstream's short convolutions. The message-gate kernel serves Inkling-2-Mini only. The attention-residual, SwiGLU and head-norm kernels also run on Inkling-2-Small, which GPU parity tests at its widths and Halo's EP and EP+ETP tests on four H200s checked. The relative-attention, short-convolution and output-gate kernels were tested at Mini's widths only, and no reference row of Inkling-2-Small was measured. Nothing was measured on H100, B300 or RTX 6000 PRO, and the full sweep was not run on B200.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @NeelM0906, 2026-12-02
