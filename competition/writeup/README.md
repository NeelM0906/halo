---
title: Fused softcapped CE and cached EP prelude for Gemma 4
emoji: ⚡
colorFrom: gray
colorTo: gray
sdk: static
app_file: index.html
pinned: false
short_description: Halo opt-gemma, 1.0841x EP2 SFT throughput on two H200s
---

# Fused softcapped cross-entropy, batched SM90 AdamWBF16 and a cached EP prelude for Gemma 4 26B-A4B in Halo

Team lead: @NeelM0906

With this change Halo trains `google/gemma-4-26B-A4B-it` EP2 SFT 1.0841 times faster on two H200s (+8.41%) and cuts peak allocated memory at every point that fits (for example from 126.0 to 118.4 GiB at sequence length 1k, batch 5). The geometric mean over the five fitting points of the reference row goes from 5,838.6 to 6,329.6 tokens per second per GPU. Every point got faster, and all seven of the competition kit's training-equivalence checks passed on every repeat. The code is on the [`opt-gemma` branch of our Halo fork](https://github.com/NeelM0906/halo/tree/opt-gemma), in the `opt-gemma` track, category `sft-step-time`. The judged numbers are from head `bfb7c6fc`, and the code under `halo/` on the branch is identical to it.

## What we did and why

The reference row `gemma4-26b-a4b-sft-ep2` runs full-weight SFT of `google/gemma-4-26B-A4B-it` across two H200s with expert parallelism 2. Profiling the base commit (`f08583f6`) on two H200s showed three costs left on the table for this model:

1. Unfused 262,144-row head. `halo/model_loading/liger` disabled Liger's fused linear cross-entropy for `Gemma4ForConditionalGeneration`, the wrapper class every Gemma 4 checkpoint loads as, and refused any model with logit softcapping. Each step therefore materialized the full `[tokens, 262144]` logits tensor and its fp32 upcast before computing the loss.
2. Per-tensor optimizer launches on SM90. `AdamWBF16` stepped one parameter per CUDA kernel launch on SM90 (627 active parameters on this row), even though Halo already batched up to 256 bf16 parameters per launch on SM100 and SM103.
3. Unnecessary host work before gradient clipping. Before the clip on every step, the deferred expert-parallel gradient sweep walked and classified every parameter and unwrapped the model from scratch. Alternating-block host timing (`scripts/opt_gemma/host_timing.py`) measured that per-step prelude at 22 to 25 ms of host time per step.

## Method

The diff under `halo/`, `tests/` and `agent-docs/` at `bfb7c6fc` is 26 files, 465 lines added and 110 removed.

- Fused softcapped linear cross-entropy (`halo/model_loading/liger/family_specs.py`, `dispatch.py`, `cross_entropy.py`). The Gemma 4 family spec now applies to `Gemma4ForConditionalGeneration` so the wrapper inherits its language tower's Liger defaults. `cross_entropy.py` passes `final_logit_softcapping` (30 on Gemma 4) to Liger's kernel, which applies the softcap in fp32 inside the fused pass, and sizes each loss chunk to about 2^29 logits instead of Liger's default 64-token chunks on a 262,144-row vocabulary.
- Batched SM90 AdamWBF16 (`halo/optimizers/adamw_bf16.py`). Enabled Halo's batched multi-tensor launch (up to 256 bf16 parameters per launch) on SM90 with bit-identical updates to one launch per tensor.
- Cached per-step EP prelude (`halo/trainers/parallelism/grad_sync.py`, `halo/trainers/distributed_trainer.py`, `ep_layers.py`). Parameter classification for the deferred EP sweep is now built once per model (wrapping clears the cache, and `requires_grad` is still checked on every call), and the top-level model unwrap is memoized per model object by reference. `host_timing.py --verify` checked the cached prelude against the uncached walk inside a live two-H200 run.

We also tried serving masked rows inside Gemma 4's sliding window through FlexAttention at 1k tokens, and reverted it (`bfb7c6fc`): it failed the kit's `loss_mean` check at sequence length 1k, batch 1, and gating it on the row's token count would have tuned it to the benchmark.

## Results

We measured with the competition kit: `compare.py run` of `gemma4-26b-a4b-sft-ep2` against Halo commit `f08583f65e4b`, on two H200s in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Each point is the median of 3 interleaved repeats per side after one discarded warm-up launch per side, 25 steps each, seed 42.

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup | Peak GiB, base → head |
|---|---|---|---|---|
| seq 1k, batch 1 | 2,948.8 | 3,243.6 | 1.100 | 101.9 → 100.5 |
| seq 1k, batch 5 (largest) | 7,515.3 | 7,998.2 | 1.064 | 126.0 → 118.4 |
| seq 2k, batch 1 | 5,289.4 | 5,807.5 | 1.098 | 101.9 → 100.6 |
| seq 2k, batch 2 (largest) | 7,708.6 | 8,351.8 | 1.083 | 118.1 → 112.5 |
| seq 4k, batch 1 (also the largest) | 7,508.7 | 8,074.0 | 1.075 | 121.9 → 117.7 |
| seq 8k, 16k, 32k | does not fit | does not fit | – | – |

All five fitting speedups are outside their point's noise margin, and their geometric mean is 1.0841 (+8.41%). Peak allocated memory drops at every point by 1.3 to 7.6 GiB because the `[tokens, 262144]` logits tensor is never materialized. All seven checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) passed on every repeat, and every optimizer step updated all 627 parameters on both sides. The full logs, `result.json` and the kit's report are in `competition/artifacts/full-h200-20261208`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 2048x1
```

Run it from the root of a clean checkout in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, on two H200s, once on base commit `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and once on the `opt-gemma` branch. Each run prints a `REFERENCE_RESULT` line holding `batch_digests_sha256: c07f3049d4b43f23...`. From an empty HF cache and data root with the 51.6 GB model download and data build included, the branch finished in 2.8 minutes (170 s; 84.6 s inside `compare.py measure`, 5,421.7 tokens/s/GPU, 100.6 GiB peak) and the base commit finished in 3.4 minutes (203 s; 115.9 s inside `compare.py measure`, 5,118.5 tokens/s/GPU, 101.9 GiB peak; `competition/artifacts/reproduce-h200-20261213`).

## Models, data and software

- Model: `google/gemma-4-26B-A4B-it`, revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, as pinned by the reference row.
- Data: `HuggingFaceH4/ultrachat_200k`, split `train_sft`, revision `8049631c405ae6576f93f445c6b8166f76f5505a`, as pinned by the reference row.
- Software: Halo 1.3.0 at competition commit `f08583f65e4b`, in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- Reused work: none from outside Halo. The fused head uses Liger Kernel's own `final_logit_softcapping` support, which Halo already depends on.

## Limitations

- Sequence lengths 8k, 16k and 32k do not fit on two H200s on either side, so they have no measured number.
- The gain is smallest at sequence length 1k, batch 5 (1.064), where the step is least host-bound.
- The fused head covers Gemma 4's softcap only; a family with a vocabulary cut is still refused by the fused loss.
- The prelude cache was measured on this EP2 row only, and nothing was measured on H100, B200, B300 or RTX 6000 PRO.

## Platforms used

- **Hugging Face Jobs** (`h200x2` flavor for two-GPU profiles, host-timing A/B checks, previews and the full `compare.py run`; `h200` for single-GPU head-loss and attention microbenchmarks; `cpu-performance` and `cpu-upgrade` for in-image CPU test gates) ran every job through `scripts/opt_gemma/hf_jobs.py` in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- **Hugging Face Storage Bucket** (`LordNeel/halo-runs`) stored job logs, traces and benchmark reports synced back into `competition/artifacts/`.
- **Claude Code** (`claude-opus-5-5`) wrote the code, ran the jobs and drafted the branch documentation. The redacted session log is committed at `competition/trajectories/opt-gemma-trajectories.tar.gz`.

No partner platform was used (`partner_tracks: []`).

