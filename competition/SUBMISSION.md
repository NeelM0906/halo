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

`halo/models/families/inkling2.py` swaps the kernels in on CUDA and keeps upstream's forwards elsewhere. Every kernel compiles while the model loads, and each one rounds where upstream rounds, so the row's batch digests and loss checks pass on every repeat. The residual kernel keeps only its inputs and a few scalars a position for the backward, so peak memory falls at every point too.

## Result

The geometric mean over the row's points goes from 2417.4 to 3576.5 tokens/s/GPU, a gain of 1.4795 (+47.95%), with no point slower. `compare.py run` measured the reference row on one H200 against base `db5cca3f`, 25 steps, 3 interleaved repeats per side, seed 42, and all seven checks passed on every repeat. Tokens/s/GPU, base to head:

| Point | Base | Head |
|---|---|---|
| seq 1k, batch 1 | 1072.2 | 1241.4 |
| seq 1k, largest batch that fits (16) | 2705.3 | 4211.0 |
| seq 2k, batch 1 | 2161.8 | 2541.7 |
| seq 2k, largest batch that fits (8) | 2870.4 | 4624.9 |
| seq 4k, batch 1 | 2671.3 | 4244.5 |
| seq 4k, largest batch that fits (5) | 2902.9 | 4681.8 |
| seq 8k, batch 1 | 2742.1 | 4372.5 |
| seq 8k, largest batch that fits (2) | 2815.9 | 4492.3 |
| seq 16k, batch 1 (also the largest batch that fits) | 2616.4 | 3991.6 |

Seq 32k does not fit on one H200 on either side. The logs, `result.json` and the kit's report are in `competition/artifacts/full-h200-20261203`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

It needs one GPU. We measured on H200, where it takes 3.2 minutes from an empty scratch root and HF cache, the model download included. Its last line starts with `REFERENCE_RESULT` and holds the same `batch_digests_sha256` on the base commit and on this branch (`competition/artifacts/reproduce-h200-20261203`).

## What it builds on

Nothing published by anyone else. The kernels are new in this branch; the softcapped SwiGLU extends Halo's own fused-GLU kernel.

## Limits

The gain is smallest at 1k and 2k tokens, batch 1 (1241.4 against 1072.2, and 2541.7 against 2161.8), where host-side launch overhead still bounds the step. The kernels run on CUDA only. The message-gate kernel serves Inkling-2-Mini only; the other four also run on Inkling-2-Small, which GPU parity tests at its widths and Halo's EP and EP+ETP tests on four H200s checked, but no measurement of its reference row. Nothing was measured on H100, B300 or RTX 6000 PRO, and the full sweep was not run on B200.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @NeelM0906, 2026-12-02
