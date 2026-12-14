# Making Gemma 4 26B-A4B EP2 SFT 1.084x faster and lighter in Halo

Team lead: @NeelM0906

Track: `opt-gemma` (`google/gemma-4-26B-A4B-it`, category `sft-step-time`, reference row `gemma4-26b-a4b-sft-ep2`). Partner tracks: none. Code is on the `opt-gemma` branch of our Halo fork (`https://github.com/NeelM0906/halo/tree/opt-gemma`). Judged numbers are from head `bfb7c6fc` (code under `halo/` is identical).

## Overview

The goal on `opt-gemma` was to speed up full-weight 2-GPU Expert Parallel SFT of `google/gemma-4-26B-A4B-it` on H200 in Halo while lowering memory pressure and keeping training math equivalent.

On the default Halo base commit (`f08583f6`), the reference row `gemma4-26b-a4b-sft-ep2` averaged 5,838.6 tokens/s/GPU across the 5 fitting points (1k–4k; 8k–32k OOM on 2x H200). Profiling showed three avoidable bottlenecks: the 262,144-vocab LM head was running unfused because Halo's Liger wrapper refused `Gemma4ForConditionalGeneration` and logit softcapping; `AdamWBF16` launched 627 separate per-tensor kernels on SM90; and the deferred EP gradient sweep walked and reclassified every parameter plus unwrapped the model on the host every single step (22–25 ms/step).

Fixing all three lifts geometric mean throughput from 5,838.6 -> 6,329.6 tokens/s/GPU — a **1.0841x (+8.41%)** speedup — and cuts peak allocated memory on every fitting point by 1.3 to 7.6 GiB (e.g., 126.0 -> 118.4 GiB at 1k batch 5). All 7 training-equivalence checks pass on every repeat.

## Methods

Diff under `halo/`, `tests/`, and `agent-docs/` at `bfb7c6fc` is 26 files (+465 / -110 lines).

1. **Fused softcapped linear cross-entropy (`halo/model_loading/liger/family_specs.py`, `dispatch.py`, `cross_entropy.py`):** Every Gemma 4 checkpoint loads as `Gemma4ForConditionalGeneration`, which Halo's Liger dispatch forced off the fused head, and `cross_entropy.py` rejected any model with `final_logit_softcapping`. As a result every step materialized the full `[tokens, 262144]` logits tensor and its fp32 upcast. We enabled the Gemma 4 family spec on the wrapper class so it inherits the language tower's Liger defaults, passed `final_logit_softcapping=30` to Liger's fused kernel (which applies it in fp32), and sized loss chunks to ~2^29 logits instead of Liger's default 64-token chunks on a 262k vocab.
2. **Batched SM90 `AdamWBF16` (`halo/optimizers/adamw_bf16.py`):** Enabled Halo's multi-tensor batched optimizer launch (up to 256 bf16 parameters per launch) on SM90, matching SM100/SM103 with bit-identical updates to 1 launch per tensor.
3. **Cached per-step EP prelude (`halo/trainers/parallelism/grad_sync.py`, `distributed_trainer.py`, `ep_layers.py`):** Alternating-block host timing (`scripts/opt_gemma/host_timing.py`) measured 22–25 ms/step of pure host overhead classifying parameters and unwrapping the model before every gradient clip. We now cache parameter classification once per model (invalidated on wrap, still reading `requires_grad` on every call) and memoize the top-level model unwrap by object reference. `host_timing.py --verify` checked exact equivalence against the uncached walk in a live 2x H200 run.

### What we tried and rejected

- **FlexAttention for masked sliding-window rows at 1k (reverted in `bfb7c6fc`):** Failed the kit's `loss_mean` equivalence check at seq 1k, batch 1. We rejected gating it on token count because that would have tuned specifically to the benchmark rather than fixing Halo cleanly.

## Results

Measured with `compare.py run gemma4-26b-a4b-sft-ep2` against base `f08583f65e4b` on 2x H200 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`), 25 steps, 3 interleaved repeats per side, seed 42:

| Point | Base tok/s/GPU | Head tok/s/GPU | Speedup | Peak GiB (base -> head) |
|---|---|---|---|---|
| seq 1k, batch 1 | 2,948.8 | 3,243.6 | 1.100 | 101.9 -> 100.5 |
| seq 1k, batch 5 (largest) | 7,515.3 | 7,998.2 | 1.064 | 126.0 -> 118.4 |
| seq 2k, batch 1 | 5,289.4 | 5,807.5 | 1.098 | 101.9 -> 100.6 |
| seq 2k, batch 2 (largest) | 7,708.6 | 8,351.8 | 1.083 | 118.1 -> 112.5 |
| seq 4k, batch 1 (largest) | 7,508.7 | 8,074.0 | 1.075 | 121.9 -> 117.7 |
| seq 8k, 16k, 32k | OOM | OOM | — | — |

All 5 speedups are outside noise (geomean **1.0841x / +8.41%**), peak memory drops across the board, all 7 kit checks passed on every repeat, and all 627 parameters updated on every step on both sides. Full artifacts are in `competition/artifacts/full-h200-20261208`.

## Limitations

- Seq 8k, 16k, and 32k OOM on 2x H200 on both base and head, so they are unmeasured.
- Smallest gain is at 1k batch 5 (1.064x), where the step is least host-bound.
- Fused head supports Gemma 4's softcap only; families with a vocabulary cut remain refused by the fused loss.
- Prelude caching was measured on this EP2 row only; nothing was benchmarked on H100, B200, B300, or RTX 6000 PRO.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 2048x1
```

Run from a clean checkout in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 2x H200 on base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and `opt-gemma`. Timed from an empty HF cache and data root (51.6 GB model download + data build included), `opt-gemma` finished in **2.8 minutes (170 s)** (84.6 s inside `compare.py measure`, 5,421.7 tok/s/GPU, 100.6 GiB peak) and base finished in **3.4 minutes (203 s)** (115.9 s inside `compare.py measure`, 5,118.5 tok/s/GPU, 101.9 GiB peak). Both printed identical `batch_digests_sha256` (`c07f3049d4b43f23...`; `competition/artifacts/reproduce-h200-20261213`).

## Models, data and software

- `google/gemma-4-26B-A4B-it`, revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.
- `HuggingFaceH4/ultrachat_200k` (`train_sft`), revision `8049631c405ae6576f93f445c6b8166f76f5505a`.
- Halo 1.3.0 (`f08583f65e4b`), image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- Reused work: none outside Halo (uses Liger Kernel's built-in `final_logit_softcapping`, already a Halo dependency).

## Platforms used

- **Hugging Face Jobs** (`h200x2` for 2-GPU profiles, host-timing A/B checks, previews, full `compare.py run`, and cold reproduce verification; `h200` for single-GPU microbenchmarks; `cpu-performance` and `cpu-upgrade` for in-image CPU tests) via `scripts/opt_gemma/hf_jobs.py`.
- **Hugging Face Storage Bucket** (`LordNeel/halo-runs`) held job logs and reports synced into `competition/artifacts/`.
- **Claude Code** (`claude-opus-5-5`) wrote the code and ran the jobs; redacted session logs are committed at `competition/trajectories/opt-gemma-trajectories.tar.gz`.

No partner platform was used (`partner_tracks: []`).
