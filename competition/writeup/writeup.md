# Making Inkling-2-Mini LoRA SFT 2.99x faster in Halo

Team lead: @NeelM0906

Track: `opt-inkling` (`thinkingmachines/Inkling-2-Mini`, category `sft-step-time`, reference row `inkling2-mini-sft-lora-1gpu`). Best-use track: Modal. Code is on the `opt-inkling` branch of our Halo fork (`https://github.com/NeelM0906/halo/tree/opt-inkling`). Judged numbers are from head `26e98d87` (code under `halo/` on the branch is identical).

## Overview

The goal on `opt-inkling` was to make single-GPU LoRA SFT of `thinkingmachines/Inkling-2-Mini` in Halo as fast as possible on H200 without changing training math.

On the default Halo base commit (`db5cca3f`), the reference row `inkling2-mini-sft-lora-1gpu` (rank-16 attention LoRA, frozen experts) averaged 2,491.2 tokens/s/GPU across the 9 fitting points of the sweep. Profiling showed the GPU sitting idle 55% of the time at 4k batch 1 (and 80% idle at 1k batch 1 waiting on ~17,500 kernel launches), with generic eager elementwise ops and FlexAttention taking most of the busy time.

Across five profiling-driven optimization rounds, we lifted the geometric mean throughput from 2,491.2 -> 7,440.6 tokens/s/GPU, a **2.9867x (+198.67%)** speedup on one H200. Every point got faster (2.70x to 3.55x), peak memory dropped on 7 of 9 points, and all 7 training-equivalence checks passed on every repeat.

![Tokens per second per GPU at each point of the reference row, base against head 26e98d87](throughput-h200.png)

## Methods

We profiled before writing code and re-profiled after every round because fixing one bottleneck immediately exposed the next. Under gradient checkpointing, every forward op also runs in recompute and in backward, so cutting a bottleneck pays back three times per step. Every custom kernel compiles during model load via Halo's `register_kernel_warmup` (zero mid-run compile), keeps upstream's bf16 rounding points exact, and falls back to upstream forwards on CPU (`halo/models/families/inkling2.py`). Total diff at `26e98d87` is 50 files (+5,802 / -156 lines).

1. **Round 1 — Fused elementwise Triton kernels (geomean 1.4795x):** On 1x B200 (4k batch 1), generic PyTorch elementwise ops took 46% of busy GPU time. We replaced four eager chains with fused forward/backward Triton kernels in `halo/kernels/`:
   - Attention residuals (`attention_residual.py`): reads block states in place instead of storing fp32 stacked normalized states for backward.
   - Message gate (`message_gate.py`): fuses both RMS norms and the fp32 gated mix while keeping the three projections as normal modules so FSDP2/PEFT hooks stay intact.
   - Softcapped SwiGLU (`fused_glu.py`): added `GluCombine.softcapped_silu` to Halo's existing fused GLU kernel.
   - Per-head norms (`head_norm.py`): one kernel pair handles plain, scaled, and log-scaled L2 clips plus unweighted RMS norm.
2. **Round 2 — Replacing FlexAttention and neighbours (geomean 2.2653x):** Once elementwise ops were fused, FlexAttention took 45% of GPU time at 16k tokens, running at only 40–58 TF/s on H200 because of its `score_mod` relative-logit gather.
   - Relative attention (`relative_attention.py`): reads relative logits as a band so each tile's bias is a strided rectangle, avoiding backward atomics completely. Forward + backward at 16k dropped from 106 ms -> 17.6 ms.
   - Short convolutions (`short_convolution.py`) and output gate (`sigmoid_gate.py`): one fp32 pass each way, stopping taps cleanly at document boundaries and padding.
3. **Round 3 — Eliminating host launch overhead and slow band GEMM (geomean 2.6635x):** At 1k batch 1 the GPU was still 80% idle waiting on ~17,500 launches, and at 16k cuBLAS spent ~170 ms/step on 1-element-aligned kernels for the 1,537-wide odd-stride band.
   - Per-layer CUDA graphs (`halo/models/layer_graphs.py`): captures each layer's forward and recompute+backward into CUDA graphs sharing one memory pool (<=8,192 tokens, single process), replacing ~150 kernel launches per pass with 1 graph replay.
   - Band kernel (`relative_band.py`): Triton kernel writes the 1,537-wide band and backward reads only active columns.
4. **Round 4 — Matmuls, aligned LM head, and optimizer (geomean 2.9085x):** Profiling at 16k exposed torch's CUTLASS grouped GEMM reading expert weights at ~2.6 TB/s and the 200,058-row LM head hitting 2-element-aligned cuBLAS kernels.
   - SM90 Triton grouped GEMM (`halo/kernels/grouped_mm.py`): 1.2x–1.4x faster expert forward and input gradient up to 16,384 routed rows (torch keeps weight gradient and larger/narrower calls).
   - Aligned LM head (`halo/models/aligned_head.py`): splits the 200,058 rows into one aligned 200,056-row GEMM + one 2-row GEMM into 8-aligned logits, cutting head time from 55 ms -> 22 ms each way at 16k.
   - Fused logit softcap (`halo/kernels/softcap.py`), transpose-free 32-query backward attention tiles, plus batched SM90 `AdamWBF16` (up to 256 tensors/launch, ported from `opt-gemma`) and single-`addmm` LoRA (`halo/models/lora_linear.py`, ported from `opt-meta`).
5. **Round 5 — Launch-by-launch relative attention and TMA grouped GEMM (geomean 2.9867x):**
   - Folded band construction into the attention op and removed zero-filling the band gradient.
   - Residue-mod-8 row grouping in `relative_band.py` switched 2-byte stores to 16-byte vector accesses: 16k band build dropped 0.79 ms -> 0.44 ms and states gradient 1.02 ms -> 0.67 ms.
   - Longest-key-tile-first scheduling in k/v backward removed tail stragglers on causal layers (16k full layer 9.37 ms -> 8.13 ms), and per-head k/v grid splitting at 1k batch 1 improved SM occupancy deterministically (0.188 ms -> 0.138 ms).
   - Persistent TMA grouped GEMM for mid-sized expert receives and input gradients (1.05x–1.16x over CUTLASS at 32,768 rows).

### Ideas we tested and rejected

- **Fused Triton LoRA linear (reverted):** Passed all parity checks but gave 0 gain. Reason: at rank 16, Triton launch overhead roughly matched PEFT's small eager ops.
- **Raising CUDA graph token cap from 8,192 -> 20,480 (rejected):** Ran 1–3% slower in 1-repeat previews and added ~5 GiB peak memory.
- **Storing score gradients for query backward (rejected):** Helped full layers but cost sliding layers 0.85–0.93 ms at 16k, and 5 of 6 layers are sliding.
- **Triton RMSNorm (rejected):** Did not beat PyTorch's fused kernel at Mini's width.
- **In-register relative logit computation (blocked):** Requires a per-row register shift that Triton 3.6 cannot express.

## Results

Measured with `compare.py run inkling2-mini-sft-lora-1gpu` against base `db5cca3f` on 1x H200 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`), 25 steps, 3 interleaved repeats per side, seed 42:

| Point | Base tok/s/GPU | Head tok/s/GPU | Speedup | Peak GiB (base -> head) |
|---|---|---|---|---|
| seq 1k, batch 1 | 1,328.7 | 4,719.2 | 3.552 | 53.6 -> 54.9 |
| seq 1k, batch 16 (largest) | 2,708.0 | 8,853.8 | 3.269 | 119.2 -> 104.5 |
| seq 2k, batch 1 | 2,284.7 | 6,300.1 | 2.758 | 58.0 -> 58.5 |
| seq 2k, batch 8 (largest) | 2,867.7 | 8,633.6 | 3.011 | 119.2 -> 104.5 |
| seq 4k, batch 1 | 2,681.6 | 7,235.8 | 2.698 | 66.7 -> 65.8 |
| seq 4k, batch 5 (largest) | 2,899.3 | 8,534.7 | 2.944 | 136.6 -> 118.3 |
| seq 8k, batch 1 | 2,742.3 | 7,666.6 | 2.796 | 84.2 -> 80.3 |
| seq 8k, batch 2 (largest) | 2,816.1 | 8,242.8 | 2.927 | 119.2 -> 104.5 |
| seq 16k, batch 1 (largest) | 2,611.3 | 7,881.0 | 3.018 | 119.2 -> 104.5 |
| seq 32k | OOM | OOM | — | — |

Round-by-round progression (each a full 12-point, 3-repeat H200 sweep against the same base):

| Head | Round | Geomean gain | 1k b1 | 4k b1 | 8k b1 | 16k b1 |
|---|---|---|---|---|---|---|
| `8640182e` | Round 1 | 1.4795 | 1.158 | 1.589 | 1.595 | 1.526 |
| `5f31b832` | + Round 2 | 2.2653 | 1.318 | 2.187 | 2.521 | 2.712 |
| `d2fd8977` | + Round 3 | 2.6635 | 2.872 | 2.421 | 2.543 | 2.773 |
| `6fb868a9` | + Round 4 | 2.9085 | 3.581 | 2.559 | 2.696 | 2.940 |
| `26e98d87` | + Round 5 | 2.9867 | 3.552 | 2.698 | 2.796 | 3.018 |

Note: Round 5 raised head throughput on every single point (1k b1 rose 4,615.5 -> 4,719.2); its 1k b1 ratio reads slightly lower only because base ran faster in that sweep (1,289.1 -> 1,328.7). Full logs and reports are in `competition/artifacts/full-h200-20261210-26e98d87` and the earlier round folders.

## Limitations

- Smallest gains are at 4k b1 (2.698x) and 2k b1 (2.758x).
- CUDA graphs apply only to single-GPU reentrant gradient checkpointing up to 8,192 tokens (adding 1.3 GiB at 1k b1 and 0.5 GiB at 2k b1); 16k and multi-GPU runs stay eager.
- Triton grouped GEMMs target SM90 bf16 only (timed on H200); weight gradients and >65,536 routed rows stay on torch's kernel. Relative-attention tiles were tuned on H200 only. Aligned head serves plain bias-free `nn.Linear` only (sharded FSDP2/TP heads stay on `nn.Linear`).
- Seq 32k does not fit on 1x H200 on either side.
- CPU, fp32 attention, and cached decoding keep upstream forwards.
- Attention-residual, SwiGLU, and head-norm kernels were parity- and EP/EP+ETP-tested on Inkling-2-Small (4x H200), but no Inkling-2-Small reference row was benchmarked; remaining kernels were tested at Mini widths only. Nothing was benchmarked on H100, B300, or RTX 6000 PRO.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Run in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 1x H200 on both base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and `opt-inkling`. From an empty scratch root and HF cache (download included), cold runs took 2.6 min on base and 3.0 min on head `26e98d87`, both printing identical `batch_digests_sha256` (`979e095f...`; `competition/artifacts/reproduce-h200-20261210-26e98d87`). The full sweep (`compare.py run`) took 2 h 29 min on 1x H200.

## Models, data and software

- `thinkingmachines/Inkling-2-Mini`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`.
- `HuggingFaceH4/ultrachat_200k` (`train_sft`), revision `8049631c405ae6576f93f445c6b8166f76f5505a`.
- Halo 1.3.0 (`db5cca3f`), images `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (CUDA 13.0, PyTorch 2.11.0, Transformers 5.24.1) and `:blackwell-1.3.0`.
- Reused work: none outside Halo (upstream Inkling 2 modeling is the parity reference; batched `AdamWBF16` and LoRA `addmm` are ported from our own `opt-gemma` and `opt-meta` branches).

## Platforms used

- **Modal** (1x B200 per job, Dec 2–3) ran our Phase 1 baseline, 4k/8k profiler traces that drove Round 1's first three kernels, in-image GPU tests, and two partial `compare.py run` sweeps (1k/4k/8k) via `scripts/opt_inkling/modal_profile.py`. Modal billing logged 20 runs totaling $24.69 ($17.83 B200 compute, ~2.4 B200-hours). Our workspace was disabled around 05:20 UTC Dec 3, so all later work moved to HF Jobs. Artifacts: `phase1-b200-20261202`, `opt1-b200-20261202`, `opt123-b200-20261202`.
- **Hugging Face Jobs** (not a partner track, Dec 3–10 via `scripts/opt_inkling/hf_jobs.py`) ran 87 single-H200 jobs (28 h 5 min total: 55 test/reproduce/microbenchmark jobs, 11 profiles, 12 previews, and 9 `compare.py run` sweeps including all five full sweeps), 1 `h200x4` job (27 min, full Inkling 2 kernel + EP/EP+ETP test gate), and 3 CPU test jobs (9 min).
