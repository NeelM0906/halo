# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: none
- Team lead: @NeelM0906
- Branch of the public fork that holds the final code: opt-gemma
- Writeup: https://huggingface.co/spaces/LordNeel/halo-opt-gemma

## What changed and why

A profile of the row on two H200s showed three costs that the base commit leaves on Gemma 4 26B-A4B.

**The head.** `halo/model_loading/liger` forced the fused linear cross-entropy off for `Gemma4ForConditionalGeneration`, the class every Gemma 4 checkpoint loads as. It also refused any softcap, so each step built the `[tokens, 262144]` logits plane and its fp32 upcast. The Gemma 4 spec in `family_specs.py` now takes over that class's head. `cross_entropy.py` passes `final_logit_softcapping` (30) to Liger's kernel, which applies it in fp32. It also sizes each loss chunk to about 2^29 logits, where Liger's default gives a 262,144-row vocabulary 64-token chunks.

**The optimizer.** `halo/optimizers/adamw_bf16.py` lets AdamWBF16 step up to 256 bf16 parameters per launch on sm_90, as it already did on sm_100 and sm_103. The bits match one launch per tensor.

**The prelude.** Before the clip, the deferred EP gradient sweep classified every parameter and unwrapped the model on every step. That cost about 22 to 25 ms of host time a step. `halo/trainers/parallelism/grad_sync.py` now builds the classes once per model; the wrap clears them, and `requires_grad` is still read on every call. `halo/trainers/distributed_trainer.py` memoizes the top-level unwrap per model object, held by reference.

All seven of the kit's checks passed on every repeat at every point that fits.

## Result

The geometric mean over the row's points goes from 5838.6 to 6329.6 tokens/s/GPU, a gain of 1.0841 (+8.41%), with no point slower. `compare.py run` measured the row on two H200s against base `f08583f6`, with 25 steps, 3 interleaved repeats per side and seed 42. Tokens/s/GPU, base to head:

| Point | Base | Head |
|---|---|---|
| seq 1k, batch 1 | 2948.8 | 3243.6 |
| seq 1k, largest batch that fits (5) | 7515.3 | 7998.2 |
| seq 2k, batch 1 | 5289.4 | 5807.5 |
| seq 2k, largest batch that fits (2) | 7708.6 | 8351.8 |
| seq 4k, batch 1 (also the largest batch that fits) | 7508.7 | 8074.0 |

Sequence lengths 8k, 16k and 32k do not fit on two H200s on either side. Peak allocated memory is lower on the head at every point, for example 126.0 to 118.4 GiB at sequence length 1k, batch 5. The logs, `result.json` and the kit's report are in `competition/artifacts/full-h200-20261208`, at head `bfb7c6fc`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 2048x1
```

It needs two GPUs, measured on H200. Timed from a clean checkout with an empty HF cache and data root, model download and data build included, it took 2.8 minutes (170 s) on this branch and 3.4 minutes (203 s) on `base_commit`, and both printed the same `batch_digests_sha256` (`competition/artifacts/reproduce-h200-20261213`).

## What it builds on

Nothing published by anyone else. The fused head uses Liger Kernel's own `final_logit_softcapping` support, which Halo already depends on.

## Limits

The gain is smallest at sequence length 1k, batch 5 (7998.2 against 7515.3), where the step is least host-bound. The fused head covers Gemma 4's softcap only; a family with a vocabulary cut is still refused by the fused loss. The prelude cache was measured on this EP row only, and nothing was measured on H100, B200, B300 or RTX 6000 PRO.

A change that ran the sliding-window layers through FlexAttention at 1k was tried and reverted (`bfb7c6fc`): it failed `loss_mean` at sequence length 1k, batch 1.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @NeelM0906, 2026-12-04
