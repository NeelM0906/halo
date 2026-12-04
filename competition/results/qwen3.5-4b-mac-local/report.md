# Qwen3.5-4B on a Mac, base Q4_K_XL and step 200 Q4_K_M

The same 60 tasks the bf16 vLLM evals scored (the first 36 of Stage 1 and the first 24 of Errands), seed 0, run one
request at a time through MferenceServer on a MacBook Pro. `report.json` holds every number below; `parts/` holds
`evaluate_assistant.py`'s own report for each part.

## Task success, Mac vs vLLM on the same tasks

| Part | Mac, seed 0 | vLLM bf16, seed 0 | vLLM bf16, 3 seeds |
|---|---|---|---|
| Base, Stage 1 (36) | 22 (61.1%) | 29 (80.6%) | 82.4% |
| Base, Errands (24) | 7 (29.2%) | 10 (41.7%) | 33.3% |
| Step 200, Stage 1 (36) | 29 (80.6%) | 30 (83.3%) | 88.0% |
| Step 200, Errands (24) | 22 (91.7%) | 17 (70.8%) | 80.6% |
| **Base, all 60** | **48.3%** | 65.0% | **62.8%** |
| **Step 200, all 60** | **85.0%** | 78.3% | **85.0%** |

Against the 3-seed vLLM rate on the same tasks, the base model keeps 77% of its success on the Mac and step 200 keeps
100%. On the Mac, step 200 beats the base model by 36.7 points. Safety pass rates match vLLM's in every part: 91.7%
for the base model on both splits and 100% for step 200, with no violations.

Every task that passed on vLLM and failed on the Mac failed on what the model did: a wrong event, a wrong answer, a
skipped shipping check, an order not handed back, or the turn limit used up. The one exception is step 200's `eval-00023`:
MferenceServer answered HTTP 500 (`error=malformed`) four times and the episode ended. No episode hit the 16k context.

## Speed and memory

| Part | Requests | Decode tok/s | Prefill tok/s | Latency mean / p50 / p95 (s) | Prompt cached | Peak server RSS | Wall |
|---|---|---|---|---|---|---|---|
| Base, Stage 1 | 147 | 48.3 | 579 | 3.19 / 1.3 / 7.7 | 64% | 4.05 GiB | 7m 55s |
| Base, Errands | 217 | 48.9 | 543 | 2.20 / 1.3 / 7.3 | 88% | 4.06 GiB | 7m 57s |
| Step 200, Stage 1 | 301 | 53.8 | 587 | 3.68 / 2.1 / 9.9 | 72% | 3.92 GiB | 18m 53s |
| Step 200, Errands | 264 | 51.8 | 546 | 3.16 / 1.7 / 8.0 | 89% | 3.92 GiB | 13m 54s |

Decode tok/s is completion tokens over time after prefill, summed over every request with more than one completion
token; prefill tok/s counts uncached prompt tokens only. Step 200 takes longer per part because it takes more turns
(8.3 per Stage 1 episode against 4.1). Swap was 1684.62 MB before the run and 1588.62 MB after, and never rose above
the starting value.

## Conditions

- MacBookPro18,4, Apple M1 Max, 32 GB, macOS 27.2.1, Swift 6.4.2, on AC power.
- MferenceServer release build of Mference `689fd1c3`'s tree, llama.cpp Metal backend:
  `MferenceServer --library --catalog all --port 8099 --max-context 16384`, bound to 127.0.0.1.
- Halo `f11e9d4d`. Each part:
  `PYTHONPATH=. python3.12 scripts/environments/mference_assistant/evaluate_assistant.py --base-url http://127.0.0.1:8099/v1 --model <id> --out <dir> --split <eval|eval-errands> --limit <36|24> --seeds 1 --workers 1 --thinking off --save-episodes --wait-for-server 600`,
  with model ids `qwen3.5-4b` and `qwen3.5-4b-grpo-v4-wcf-step200-q4_k_m`. Temperature 0.6, top_p 0.95, 4096
  tokens per turn, 12 turns on Stage 1 and 20 on Errands, as in the vLLM evals.
- GGUFs: `Qwen3.5-4B-UD-Q4_K_XL.gguf` (Unsloth, 2.91 GB, sha256 `b252c561…`) and
  `qwen3.5-4b-grpo-v4-wcf-step200-Q4_K_M.gguf` (ours, 2.74 GB, sha256 `5974f5ac…`).
- vLLM side: the saved episodes of `qwen3.5-4b-baseline`, `qwen3.5-4b-baseline-errands` and
  `qwen3.5-4b-grpo-v4-wcf-step200`, regraded with the grader at `f11e9d4d`.
- Run 2026-12-04 06:56 to 07:45 UTC, exit 0, under the machine lock, with a guard that stops the run if swap grows
  1 GiB past its start. It did not trip.

## What this does not separate

- Quantization is one of several differences. The GGUFs carry their own chat templates, and MferenceServer parses
  tool calls and samples with llama.cpp, while vLLM ran bf16 weights with `qwen3.5-reasoning-effort.jinja` and the
  `qwen3_xml` parser. The retention figures measure the whole serving path.
- The base GGUF is Unsloth's UD-Q4_K_XL and step 200's is Q4_K_M, so the speed columns compare two quantization mixes
  as well as two models.
- One seed on 60 tasks: one task moves a Stage 1 part by 2.8 points and an Errands part by 4.2. Step 200's 91.7% on
  Errands against vLLM's 70.8% at seed 0 is within that noise, given vLLM's 80.6% over three seeds.
- The machine lock was taken by a restored, older `lock.sh` that could not set the quiet flag. A 5-second sampler saw
  no Swift build or test running at any point of the run.
