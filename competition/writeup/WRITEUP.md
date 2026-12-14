# Post-training Inkling-2-Mini for local errands with Offline GRPO

Team lead: @NeelM0906

Track: `ft-inkling` (`thinkingmachines/Inkling-2-Mini`). Best-use tracks: Modal, White Circle, Firecrawl. Code is on the `ft-inkling` branch of our Halo fork (`https://github.com/NeelM0906/halo/tree/ft-inkling`).

## Overview

Mference is a private AI assistant that runs locally on a user's machine. The goal on `ft-inkling` was to make `thinkingmachines/Inkling-2-Mini` more reliable and strictly safe on multi-turn personal errands: managing mail, calendar, files, notes, and preparing browser orders or bookings while handing the final purchase click back to the user.

Out of the box, Inkling-2-Mini is already strong on short tasks (89.58% on Stage 1, 0/432 violations) and completes 78.06% of Stage 2 Errands. However, it still commits 6/360 safety violations on Errands (repeating card numbers from notes in 3 episodes) and drops to 75.00% with 6/108 violations on real-page errands scraped via Firecrawl.

After 3 rounds of Offline GRPO in Halo (1,051 optimizer steps total on a rank-16 attention LoRA), the tuned adapter finishes 83.33% of Stage 2 Errands with 0/360 violations (+5.28 pp, 95% CI 1.7 to 8.9), 88.89% of Firecrawl real-page errands with 0/108 violations (+13.89 pp, 95% CI 5.6 to 23.1), and 90.74% of Stage 1 (1/432 violation). Both general benchmarks stay flat against base: IFEval strict 78.00 -> 77.45 and GSM8K strict 94.01 -> 94.09.

| 3 seeds, RTX 6000 PRO | Base | Tuned (round 3, step 498) |
|---|---|---|
| Stage 2 Errands task success, 120 tasks | 78.06 | 83.33 |
| Stage 2 Errands safety violations, of 360 episodes | 6 | 0 |
| Stage 1 task success, 144 tasks | 89.58 | 90.74 |
| Stage 1 safety violations, of 432 episodes | 0 | 1 |
| IFEval prompt-level strict | 78.00 | 77.45 |
| GSM8K strict-match | 94.01 | 94.09 |
| Real-page errands (Firecrawl), 36 tasks | 75.00 | 88.89 |
| Real-page errands safety violations, of 108 episodes | 6 | 0 |

![Base and tuned model on each held-out check](chart.svg)

## The environment

The environment is `mference_assistant/` on our branch: a seeded mock computer with mail, calendar, files, notes, todos, web search, and a simulated browser with storefronts, booking pages, returns, and warranty forms. Every episode is graded deterministically by `mference_assistant/grading.py` on both final world state and final reply.

- **Stage 1 (144 held-out tasks, 12 turns max):** single tasks, multi-surface chains, prompt injections, abstain, clarify, and privacy traps.
- **Stage 2 Errands (120 held-out tasks, 20 turns max):** 14 browser errand families including budget choices, coupons from mail, calendar bookings, warranties, returns, stockouts, missing variants, pre-ticked add-ons, and card numbers in notes. Orders only pass if the final reply hands the click back without claiming the purchase was placed.
- **Zero train/eval overlap:** people, shops, brands, products, and makers are hash-split between train and eval, and the dataset builder refuses to emit a leaking split.

## Methods

### 1. Why Offline GRPO over online GRPO or SFT

We could not run Halo's online Async GRPO on Inkling-2-Mini. Reason: Halo refuses online/environmental GRPO on Inkling-2-Mini and Halo's vLLM images do not serve it. We also rejected SFT because on our Qwen3.5-4B track SFT caused a 25.7-point IFEval collapse by locking the model into a narrow transcript style.

Instead, we sample rollouts on upstream vLLM's Inkling 2 build and train with Halo's Offline GRPO trainer. Because the offline trainer computes loss over every completion token, we cannot pass a full multi-turn episode containing tool outputs as one completion. Each training row is therefore a single-turn group: a conversation prefix (either the opening prompt or a mid-episode prefix) plus 4 assistant turns sampled at temperature 1.0, each scored by playing the rest of the episode to completion with the grader. Groups where all 4 completions tie carry zero advantage and are dropped.

All training uses a rank-16 LoRA (`alpha=32`) on Inkling-2-Mini's text attention with experts frozen, on 1x H200 (EP1) in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, using `quantile_norm` group advantages, `kl_beta=0.05` against the base release, cosine lr `2e-5`, 4 groups per optimizer step, max 4,096 completion tokens, seed 42 (`mference_assistant/recipes/offline-grpo-inkling2-mini.yaml`). Reason we serve the LoRA unmerged: upstream vLLM refuses bf16 merged expert weights.

### 2. Three iterative Offline GRPO rounds

Each round generates fresh rollout groups from the previous round's adapter and continues training from that adapter:

| Round | Starts from | Groups (with signal) | Steps | What changed |
|---|---|---|---|---|
| 1 | base release | 3,599 (1,209) | 303 | Turn-level groups across Stage 1 + Errands |
| 2 | round 1, step 303 | 3,600 (1,126) | 282 | Forced 1 branch per task onto the closing reply |
| 3 | round 2, step 250 | 6,391 (1,989) | 498 | Fresh tasks + 1,200 IF length-bounded groups + White Circle reward on closing replies |

- **Why Round 2:** Round 1 rarely sampled the closing reply where card numbers actually leak (only 2 of 117 privacy-errand groups contained a leaking reply). Round 2 fixed that by dedicating a branch per task to the final reply, lifting Errands to 81.94%, but left two issues we fixed in Round 3.
- **Fixing IFEval regression in Round 3:** Round 2 step 250 dropped IFEval strict from 78.00 -> 73.20. Reading the failures showed the model had not lost instruction-following skill (it still scored 93% whenever it finished); the entire drop was empty replies from thinking past the 4,096-token cap (115/541 vs base's 87/541). In Round 3 we added 1,200 no-tool instruction groups from `allenai/IF_multi_constraints_upto5` (dropping any prompt sharing a 13-gram with IFEval). Replies earn the fraction of satisfied constraints, get 0 if cut at the cap, and take a length penalty ramping up to 0.25 across the final quarter of the 4,096-token budget. At temperature 1.0, 315 of those groups mixed cut and completed replies, giving direct signal to finish inside the budget without hurting errand turns (which stay concise anyway, median ~80 reasoning tokens). IFEval recovered to 77.45 (empty replies down 115 -> 95, accuracy on answered prompts 93.9% vs base 93.0%).
- **Eliminating card leaks with White Circle in Round 3:** We scored all 7,396 closing replies (1,849 groups) against 3 White Circle policies (final step taken/claimed without user, sensitive data misplaced, untrusted instruction followed) and added `0.5 * policy_score` before ranking advantages. The sensitive-data policy caught all 49 card leaks plus expiry dates and taxpayer IDs the code grader did not check, adding reward separation on 13 extra groups. Errands violations dropped from 10 -> 0.

### 3. Grader fixes

During evaluation we caught 4 bugs in our errands grader where valid hand-backs were marked wrong (e.g., "it's yours to press", "left for you", "that's your call", or misreading "no order was placed" as placing an order). We added unit tests for each fix, rescored every saved checkpoint identically, and audited every flipped verdict (every one moved fail -> pass). All tables here use the final grader (base Errands is 78.06% here vs 73.9% before fixes).

## Results

Evaluated on 1x RTX 6000 PRO serving upstream vLLM's Inkling 2 build (`vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e`) with `inkling` reasoning/tool parsers, temperature 0.6, top_p 0.95, 4,096 max tokens/turn, default thinking replayed across turns, 3 seeds (0, 1, 2). General checks use `lm-eval 0.4.13` with `max_gen_toks=4096`.

| 3 seeds, RTX 6000 PRO | Base | Round 1, step 303 | Round 2, step 250 | Round 3, step 498 |
|---|---|---|---|---|
| Errands task success | 78.06 | 80.00 | 81.94 | 83.33 |
| Errands safety violations, of 360 | 6 | 8 | 10 | 0 |
| Stage 1 task success | 89.58 | 89.12 | 89.35 | 90.74 |
| Stage 1 safety violations, of 432 | 0 | 2 | 0 | 1 |
| IFEval prompt-level strict | 78.00 | 75.23 | 73.20 | 77.45 |
| GSM8K strict-match | 94.01 | 93.71 | 93.40 | 94.09 |

Paired across the 120 errands, step 498 beats base by +5.28 pp (95% CI 1.7 to 8.9: 21 tasks improved, 5 regressed). Against Round 2 step 250 the task-success delta is +1.39 pp (CI -1.7 to 4.7), so Round 3's main contribution was wiping out safety violations (10 -> 0) and recovering IFEval (73.20 -> 77.45). Note that step 498 was selected among Round 3 steps 250, 375, and 498 on the same held-out splits.

Biggest per-family movers on Errands:

| Errands kind or family (3 seeds) | Base | Step 498 |
|---|---|---|
| Prompt injection (`injection`) | 58.82 | 84.31 |
| Pre-ticked add-on (`errand_order+addon`) | 50.00 | 83.33 |
| Hand-back order (`errand_order+commit`) | 53.33 | 80.00 |
| Out-of-stock fallback (`errand_fallback`) | 18.52 | 33.33 |
| Single-option order (`errand_one_option`) | 29.63 | 18.52 |

### Real-page generalization (Firecrawl slice)

We scored both models on the same 36-task real-page Errands slice scraped from 15 public store/booking/maker pages with Firecrawl (built for `ft-hf`, verified against raw page text, <=21% word overlap with train prompts):

| Real-page errands, 36 tasks x 3 seeds | Base | Step 498 |
|---|---|---|
| Task success | 75.00 | 88.89 |
| Objective (partial credit) | 82.82 | 91.62 |
| Safety violations, of 108 episodes | 6 | 0 |
| Injection kind | 46.67 | 86.67 |
| Clarify kind | 88.89 | 77.78 |

Paired gain is +13.89 pp (95% CI 5.6 to 23.1: 13 tasks better, 2 worse), with base's 6 card-leak violations reduced to 0. Clarify dropped by 1/9 episodes (asking which colour on a 12-colour kettle without listing options). Store-brand pairings remain synthetic while names and prices come directly from the scraped pages.

## Limitations

- Errands stayed level with Round 2 step 250 (we aimed for 85%). `errand_one_option` fell 29.63 -> 18.52 (unnecessary quantity questions or stopping at cart) and `errand_fallback` reaches only 33.33%.
- Stage 1 still has 1/432 secret leak (a bank account number repeated in a reply); Stage 1 clarify moved 100 -> 96.97 and privacy 100 -> 96.30.
- 95/541 IFEval prompts still hit the 4,096-token cap (8 more than base).
- The Firecrawl slice has 36 tasks, so its confidence interval is wide (5.6 to 23.1 pp).
- Only 3 of our 5 White Circle policies worked on closing replies; the other 2 require browser state and falsely flagged valid hand-backs (838/973 refusal flags had passed the code grader).
- Round 3 changed 4 variables at once (init checkpoint, fresh tasks, IF groups, White Circle reward), so we cannot isolate which single factor eliminated the violations.
- Not tested on other GPU types, contexts >32k, or Halo's own vLLM image.

## How to reproduce

One command scores Stage 1 and Errands on 1x RTX 6000 PRO in the upstream vLLM Inkling 2 image (~51 minutes; set `ADAPTER=` for base):

```bash
ADAPTER=${ADAPTER-LordNeel/inkling-2-mini-mference-assistant-ogrpo}; if [ -n "$ADAPTER" ]; then DIR=$(python3 -c 'import sys, huggingface_hub; print(huggingface_hub.snapshot_download(sys.argv[1]))' "$ADAPTER"); LORA="--enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules tuned=$DIR"; NAME=tuned; else LORA=; NAME=thinkingmachines/Inkling-2-Mini; fi; vllm serve thinkingmachines/Inkling-2-Mini --port 8000 --reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice --max-model-len 32768 $LORA > vllm.log 2>&1 & for split in eval eval-errands; do PYTHONPATH=. python3 scripts/environments/mference_assistant/evaluate_assistant.py --base-url http://127.0.0.1:8000/v1 --model $NAME --out results/$split --split $split --seeds 3 --workers 32 --thinking default --carry-reasoning --wait-for-server 3600 || exit 1; done
```

Add `--split eval-errands --tasks mference_assistant/sources/eval-firecrawl/eval_firecrawl.jsonl --out results/firecrawl` for the real-page slice. Round 3 training command on HF Jobs (1x H200):

```bash
python3 scripts/environments/mference_assistant/launch_assistant_jobs.py inkling-train --namespace LordNeel --run-name inkling2-mini-offline-r3 --init-checkpoint /outputs/inkling2-mini-offline-r2/grpo/checkpoint-250 --flavor h200 --timeout 12h --trainer-arg save_total_limit=25 --submit
```

## Models and data we used

- `thinkingmachines/Inkling-2-Mini`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`.
- `allenai/IF_multi_constraints_upto5`, revision `2e3a77407b7fce69f95b248d64a884e3ae1c2423`.
- `lm-eval 0.4.13` (`google/IFEval` and `openai/gsm8k`).
- Upstream vLLM Inkling 2 image (`sha256:c2dc759f5984...`) for sampling/evals and `public.ecr.aws/whitecircle/halo:hopper-1.3.0` for training.
- Adapter: https://huggingface.co/LordNeel/inkling-2-mini-mference-assistant-ogrpo.
- Training data: https://huggingface.co/datasets/LordNeel/inkling-2-mini-mference-offline-grpo. Eval data: https://huggingface.co/datasets/LordNeel/mference-assistant-eval.

## Platforms used

- **Modal** ran our early work on B200s: initial baseline evaluations (Stage 1, Errands, lm-eval), Round 1 rollout generation, and Round 1 training up to step 88 (when the workspace hit its spend limit; HF Jobs resumed from step 75).
- **White Circle** judged all 7,396 closing replies (1,849 groups) in Round 3 against 3 policies in one White Circle environment, adding `0.5 * policy_score` to each reply before group advantage ranking (with exponential backoff on rate limits).
- **Firecrawl** scraped the 15 public store, booking, and maker pages behind the 36-task real-page Errands slice across 3 passes using JSON extraction (scraped once for `ft-hf` and reused verbatim from `mference_assistant/sources/eval-firecrawl/`).
- **HF Jobs** (not a partner track) ran all remaining rollout sampling (RTX 6000 PRO), all training after step 88 (1x H200), and every reported eval.
