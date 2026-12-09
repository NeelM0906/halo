# Triton kernels, per-layer CUDA graphs and an aligned LM head for Inkling 2 in Halo

Team lead: @NeelM0906

With this change Halo trains Inkling-2-Mini's LoRA SFT 2.9085 times faster on one H200 (+190.85%). The geometric mean over the reference row's points goes from 2,490.9 to 7,244.7 tokens per second per GPU. Every point got faster, and every point passed the competition kit's seven training-equivalence checks on all three repeats. The code is on the [`opt-inkling` branch of our Halo fork](https://github.com/NeelM0906/halo/tree/opt-inkling), in the `opt-inkling` track, category `sft-step-time`. The judged numbers are from head `6fb868a9`, and the code under `halo/` on the branch is identical to it.

![Tokens per second per GPU at each point of the reference row, base against head 6fb868a9](throughput-h200.png)

## What we did and why

The reference row `inkling2-mini-sft-lora-1gpu` trains a rank-16 LoRA on the attention of `thinkingmachines/Inkling-2-Mini` on one GPU, with every expert frozen. We profiled it before writing any code and again after each round of changes. Each profile showed a different bottleneck, so the work went in four rounds, and the gain went from 1.4795 to 2.2653, 2.6635 and 2.9085:

1. Elementwise chains. On one B200 at 4k tokens, batch 1, the GPU sat idle for 55% of the step, and PyTorch's generic elementwise kernels took 46% of the time it was busy. Most of both came from four parts of the model that upstream writes as chains of small eager ops: the attention residuals, Mini's message gates, the experts' softcapped SwiGLU, and the per-head norms of the query, key, value and relative-logit heads.
2. Attention. With those fused, FlexAttention took 45% of the GPU time at 16k tokens. Its `score_mod` gather of the relative logits ran Mini's attention at 40 to 58 TF/s on an H200.
3. Launch overhead and one slow GEMM. On an H200 at 1k tokens, batch 1, the GPU sat idle for 80% of the step, waiting on about 17,500 kernel launches. At 16k tokens, about 170 ms a step went to cuBLAS writing the relative-logits band through its slowest kernels.
4. The matmuls around the kernels. A profile at 16k tokens on one H200 showed torch's CUTLASS grouped GEMM reading Mini's expert weights at about 2.6 TB/s, and the 200,058-row LM head running on a 2-element-aligned cuBLAS kernel.

Every chain and kernel here runs in the forward, again in the recompute of gradient checkpointing, and in the backward, so a cut in one of them counts three times a step.

## Method

The kernels live in `halo/kernels/`, and `halo/models/families/inkling2.py` swaps them into the upstream forwards on CUDA. On CPU the upstream forwards run.

In round 1, each chain became one Triton kernel pair, a forward and a backward:

- Attention residuals (`attention_residual.py`). One program per token position normalizes the block states, scores them against the queries, takes the softmax and sums. It reads the block states in place. Upstream's backward holds the stacked normalized states in fp32, and the kernel keeps only its inputs and a few scalars a position.
- Message gate (`message_gate.py`). One kernel pair computes both RMS norms into the down projection's input, and another computes the gated mix in fp32. The three projections stay module calls, so FSDP2's hooks and a PEFT adapter still wrap them.
- Softcapped SwiGLU (`fused_glu.py`). Halo already had a fused GLU kernel for its expert-parallel layers. We added a softcapped SiLU mode to it, `GluCombine.softcapped_silu`.
- Head norms (`head_norm.py`). One kernel pair handles the plain, scaled and log-scaled L2 clips and the unweighted RMS norm.

Round 2 replaced the attention and its neighbours:

- Relative attention (`relative_attention.py`) replaces FlexAttention with a Triton kernel that reads the relative logits as a band. One tile's bias is then a strided rectangle, which the forward loads beside its keys and the backward writes in place without atomics. One forward and backward at 16k tokens drops from 106 ms to 17.6 ms.
- Short convolutions (`short_convolution.py`) run the static and dynamic convolutions in one fp32 pass each way, and stop every tap at a document start and at padding.
- Output gate (`sigmoid_gate.py`) runs the attention's sigmoid gate as one kernel pair between its two projections.

Round 3 took on the host and the band:

- Layer graphs (`halo/models/layer_graphs.py`). Under reentrant gradient checkpointing, a layer call's recompute and backward run back to back. Each call's forward and backward are captured once into CUDA graphs that share one memory pool, and replayed in the eager layer's place. A pass launches one graph where the eager layer launched some 150 kernels. Calls above 8,192 tokens and runs on several processes keep the eager forward.
- Relative-logits band (`relative_band.py`). The band's rows are 1,537 columns wide, an odd width that sends cuBLAS to its 1-element-aligned kernels. A Triton kernel now writes the band, and the backward reads only the columns the extent covers.

Round 4 went after the matmuls and the optimizer:

- Grouped GEMM (`halo/kernels/grouped_mm.py`). A Triton grouped GEMM for SM90 counts each expert's row tiles from the device offsets. It runs the expert forward and input gradient 1.2 to 1.4 times faster up to 16,384 routed rows. torch's kernel keeps the weight gradient and every larger or narrower call.
- Aligned head (`halo/models/aligned_head.py`). The head's 200,058 rows are not a multiple of 8. It now runs as one GEMM over the first 200,056 rows and one over the last 2, into logit rows padded to a multiple of 8, which takes the head from 55 ms to 22 ms each way at 16k tokens.
- Softcap (`halo/kernels/softcap.py`) caps the logits in one Triton pass each way instead of upstream's three fp32 passes. Its backward reads the logits before the cap, because Liger's cross-entropy writes its gradient into the capped ones.
- The relative-attention key/value gradient now scores keys against queries at 32-query tiles, so no tile is transposed in registers.
- Two ports from our opt-gemma and opt-meta branches: AdamWBF16 steps up to 256 tensors per launch on SM90, where the LoRA step had taken 240 launches, and each LoRA adapter adds its scaled update inside one `addmm` on the base output (`halo/models/lora_linear.py`). Its gradients equal PEFT's bit for bit at the row's power-of-two scaling.

Three rules held for every change:

- Training does not change. Each kernel rounds to bf16 exactly where upstream's eager chain rounds. The GPU tests hold outputs and gradients to upstream's forward and to fp64 at Mini's shapes, and the layer-graph test matches every loss and LoRA gradient of the graphed layers to the eager run's, bit for bit. The kit's `batch_digests`, `step1_loss`, `loss_band` and `loss_mean` checks pass at every point.
- Nothing compiles mid-run. Every kernel compiles while the model loads, through Halo's `register_kernel_warmup`, for each layout and dtype the model reaches. Row counts are runtime arguments, so a new batch shape selects no new binary.
- The change stays reviewable. The diff to `halo/`, the tests and the docs at `6fb868a9` is 50 files, 5,405 lines added and 144 removed.

## Results

We measured with the competition kit: `compare.py run` of `inkling2-mini-sft-lora-1gpu` against Halo commit `db5cca3f`, on one H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Each point is the median of 3 interleaved launches per side, 25 steps each, seed 42.

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup | Peak GiB, base → head |
|---|---|---|---|---|
| seq 1k, batch 1 | 1,289.1 | 4,615.5 | 3.581 | 53.6 → 54.9 |
| seq 1k, batch 16 (largest) | 2,706.5 | 8,671.2 | 3.204 | 119.2 → 104.5 |
| seq 2k, batch 1 | 2,342.6 | 6,214.6 | 2.653 | 58.0 → 58.5 |
| seq 2k, batch 8 (largest) | 2,869.5 | 8,448.5 | 2.944 | 119.2 → 104.5 |
| seq 4k, batch 1 | 2,681.5 | 6,862.7 | 2.559 | 66.7 → 65.8 |
| seq 4k, batch 5 (largest) | 2,902.4 | 8,329.2 | 2.870 | 136.6 → 118.3 |
| seq 8k, batch 1 | 2,747.1 | 7,404.9 | 2.696 | 84.2 → 80.3 |
| seq 8k, batch 2 (largest) | 2,816.5 | 8,044.7 | 2.856 | 119.2 → 104.5 |
| seq 16k, batch 1 (also the largest) | 2,613.8 | 7,683.4 | 2.940 | 119.2 → 104.5 |
| seq 32k | does not fit | does not fit | – | – |

All nine speedups are outside their point's noise margin, and their geometric mean is 2.9085. Peak memory falls at every point except 1k and 2k tokens, batch 1, where the graph pool adds 1.3 and 0.5 GiB. The full logs, `result.json` and the kit's report are in `competition/artifacts/full-h200-20261208-6fb868a9`.

Each round was measured against the same base, with a full 12-point run of 3 repeats per side on one H200:

| Head | Changes in it | Gain | 1k, batch 1 | 4k, batch 1 | 8k, batch 1 | 16k, batch 1 |
|---|---|---|---|---|---|---|
| `8640182e` | round 1 | 1.4795 | 1.158 | 1.589 | 1.595 | 1.526 |
| `5f31b832` | + round 2 | 2.2653 | 1.318 | 2.187 | 2.521 | 2.712 |
| `d2fd8977` | + round 3 | 2.6635 | 2.872 | 2.421 | 2.543 | 2.773 |
| `6fb868a9` | + round 4 | 2.9085 | 3.581 | 2.559 | 2.696 | 2.940 |

Round 3 helped most at 1k tokens, batch 1, where the host had bound the step, and round 4 raised every point. The logs are in `competition/artifacts/full-h200-20261203`, `full-h200-20261208`, `full-h200-20261208-d2fd8977` and `full-h200-20261208-6fb868a9`.

Three changes gave no gain, and none of them is in the result. A fused LoRA linear passed every check but gained nothing: at rank 16, a Triton launch costs about what PEFT's small eager ops cost, so we reverted it. We also raised the layer-graph limit from 8,192 to 20,480 tokens. In one-repeat previews it ran 1 to 3% slower at 16k tokens and at the largest batches of 1k and 4k tokens, and it held about 5 GiB more. A persistent TMA grouped GEMM, timed against torch's kernel at Mini's shapes, projected about 0.7% on the geometric mean, which we did not ship.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Run it in the Halo image, on one GPU, once in a checkout of the base commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and once on the `opt-inkling` branch, each with its own `--root`. The last line of each starts with `REFERENCE_RESULT`, and both hold the same `batch_digests_sha256`. On one H200, from an empty scratch root and HF cache with the model download included, a cold run took 2.6 minutes on the base commit and 2.8 minutes at `6fb868a9` (`competition/artifacts/reproduce-h200-20261208-6fb868a9`). The full sweep is `compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`, which took 2 hours 30 minutes on one H200.

## Models, data and software

- Model: `thinkingmachines/Inkling-2-Mini`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, as the reference row pins it.
- Data: `HuggingFaceH4/ultrachat_200k`, split `train_sft`, revision `8049631c405ae6576f93f445c6b8166f76f5505a`, the data of the recipe the row derives from.
- Halo 1.3.0 at the competition commit `db5cca3f`, in the images `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (H200: CUDA 13.0, PyTorch 2.11.0, Transformers 5.24.1) and `:blackwell-1.3.0` (B200).
- The upstream Inkling 2 modeling code in Transformers is the reference every kernel is tested against. No other published work was reused. The AdamWBF16 launches and the LoRA `addmm` come from our own opt-gemma and opt-meta branches.

## Limitations

- The gain is smallest at 4k and 2k tokens, batch 1 (2.559 and 2.653).
- The layer graphs run only on one CUDA process under reentrant gradient checkpointing, and only for calls of at most 8,192 tokens. The largest-batch points above that, 16k tokens and every multi-GPU run keep the eager layers. The graph pool raises peak memory at 1k and 2k tokens, batch 1.
- The Triton grouped GEMM runs on SM90 only, for bf16 calls of at most 16,384 routed rows, and was timed on H200 only. The aligned head serves a bias-free `nn.Linear` head with a plain weight, so a sharded (FSDP2 or TP) head runs `nn.Linear`.
- Seq 32k does not fit on one H200 on either side, so it has no number.
- The kernels run on CUDA only. On CPU the upstream forwards run, fp32 attention stays on FlexAttention, and cached decoding keeps upstream's short convolutions.
- The attention-residual, SwiGLU and head-norm kernels also run on Inkling-2-Small. We checked them with GPU parity tests at its widths and with Halo's EP and EP+ETP tests on four H200s, but did not measure its reference row. The other kernels, the grouped GEMM and the layer graphs were tested at Mini's widths only.
- Nothing was measured on H100, B300 or RTX 6000 PRO, and the full sweep ran on H200 only.

## Platforms used

- Modal, one B200 per job, on Dec 2 and early Dec 3. Modal ran the phase-1 baseline and the profiler traces at 4k and 8k tokens that chose the first three kernels of round 1. It also ran the in-image GPU tests of those kernels and two `compare.py run`s of them at 1k, 4k and 8k tokens, through `scripts/opt_inkling/modal_profile.py`. We used Modal because it had B200s on demand, with a shared volume for the model and the kit's data. Modal's billing report lists 20 runs of the app, $24.69 in all, of which $17.83 was B200 time, about 2.4 B200-hours at the $7.49 an hour Modal lists. Our Modal workspace was disabled around 05:20 UTC on Dec 3, so the rest of the work moved to Hugging Face Jobs. Artifacts: `competition/artifacts/phase1-b200-20261202`, `opt1-b200-20261202`, `opt123-b200-20261202`.
- Hugging Face Jobs, through `scripts/opt_inkling/hf_jobs.py`, which ships the branch as a git bundle into the Hopper image. It is not a partner platform. From Dec 3 to Dec 9 it ran:
    - 73 jobs on one H200 (`h200`), 23 hours 9 minutes in all: 44 in-image test jobs (4 hours 8 minutes, the reproduce check included), 11 profiles (2 hours 51 minutes), eight of which chose round 1's head norms and rounds 2 to 4, 10 short previews (3 hours 33 minutes), and 8 `compare.py run`s (12 hours 36 minutes). Four of those were the full sweeps in the table above, at 3 hours, 2 hours 37 minutes, 2 hours 30 minutes and 2 hours 30 minutes.
    - One job on four H200s (`h200x4`), 27 minutes: the GPU test gate with every Inkling 2 kernel test, EP and EP+ETP against the reference for both Inkling 2 families, and the frozen-bank load and resume tests.
    - Three CPU test jobs, 9 minutes in all.

    Eight of the H200 jobs, 1 hour 10 minutes, came after the judged run: a last profile and previews that found no further change worth shipping. The totals come from the account's jobs list. Hugging Face Jobs has no B200, so the submitted result is on H200.
