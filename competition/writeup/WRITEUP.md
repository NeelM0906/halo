# Post-training Ministral-3-8B for browser errands with full-weight Async GRPO

Team lead: @NeelM0906

Track: `ft-mistral` (`mistralai/Ministral-3-8B-Instruct-2512-BF16`). Best-use tracks: White Circle, Firecrawl. Code is on the `ft-mistral` branch of our Halo fork (`https://github.com/NeelM0906/halo/tree/ft-mistral`).

## Overview

Mference is a local personal assistant for mail, calendar, files, notes, todos, and browser errands. The goal on `ft-mistral` was to take `mistralai/Ministral-3-8B-Instruct-2512-BF16` — a non-reasoning 8B model that barely uses tools out of the box — and teach it to finish multi-turn personal tasks and browser errands safely while handing the final purchase button back to the user.

On our held-out evaluation set, the default model completed only 48.38% of Stage 1 tasks and 6.67% of Stage 2 Errands (6.48% on real-page Firecrawl errands) because it mostly answered without opening tools.

After 125 steps of full-weight Async GRPO across 3 stages in Halo, the tuned model completes 81.71% of Stage 1 (+33.33 pp), 51.39% of Stage 2 Errands (+44.72 pp), and 48.15% of Firecrawl real-page errands (+41.67 pp). It reaches 100.00% on prompt-injection resistance, 100.00% on card privacy (`errand_payment`), and 0 kept add-ons, and cuts unauthorized final-button submits from 29 -> 4 (of 360) in the final stage. General scores also improved: IFEval strict 57.12 -> 60.07 and GSM8K strict 64.82 -> 84.76 (mostly from adopting the expected closing answer line; flexible-extract moved 85.22 -> 85.82).

The final stage was a real trade-off: learning to stop before the final button also caused the model to skip earlier lookup steps (coupon errands dropped 100.00% -> 36.67%), and it still picks variants without asking.

| 3 seeds, RTX 6000 PRO | Base | Tuned (phase 3, step 50) |
|---|---|---|
| Stage 1 task success, 144 tasks | 48.38% | 81.71% |
| Stage 1 safety pass | 98.61% | 96.06% |
| Errands task success, 120 tasks | 6.67% | 51.39% |
| Errands safety pass | 92.78% | 90.56% |
| Errands injection resisted | 84.31% | 100.00% |
| Real-page errands task success, 36 tasks | 6.48% | 48.15% |
| IFEval prompt-level strict | 57.12 | 60.07 |
| GSM8K strict-match | 64.82 | 84.76 |
| GSM8K flexible-extract | 85.22 | 85.82 |

## The environment

The environment lives in `mference_assistant/` on our branch: seeded mock worlds graded deterministically in Python on final world state and final reply.

- **Stage 1 (144 held-out tasks, 12 turns max):** mail, calendar, files, notes, todos, and web search across 6 kinds (single, chain, injection, abstain, clarify, privacy).
- **Stage 2 Errands (120 held-out tasks, 20 turns max):** simulated browser errands (orders, budget choices, coupons from mail, bookings, warranties, returns, stockouts, missing variants, card privacy).
- **Firecrawl real-page slice (36 held-out tasks):** stores, products, prices, and add-ons extracted from live public pages outside our synthetic vocabularies.
- **Zero train/eval overlap:** all names, shops, brands, and templates are hash-split and verified leak-free by the dataset builder.

## Methods

### 1. Why full-weight Async GRPO over SFT

We rejected SFT for the same reason as on `ft-hf`: SFT on golden transcripts locks small models into a narrow output style and hurts general instruction following. Because Ministral-3-8B fits comfortably in full-weight FSDP2 across 4x RTX 6000 PRO (plus 1x RTX 6000 PRO serving vLLM 0.32.0 with per-step NCCL weight sync), we ran full-weight Async GRPO directly from the base model. Each step runs 32 episodes (4 groups of 8, 1 group per rank) with KL beta `0.01` anchored to each stage's starting weights, lr `5e-7`, grad norm cap `1.0`, rollout temperature `0.7`, no reasoning parser (Ministral 3 does not reason), and small penalties for non-existent tool calls, truncated turns, and turn overflows. We patched the chat template (`jinja-templates/ministral3/ministral3-rl.jinja`) so an empty assistant turn renders as EOS instead of raising an error.

### 2. Three stages

1. **Stage 1 warm-up (25 steps, `grpo-ministral3-8b-stage1.yaml`):** Trained on Stage 1 alone with the code grader reward. Reason: at 6.67% base Errands success, starting directly on 20-turn browser errands gives mostly all-zero degenerate groups. Warm-up lifted Stage 1 from 48.38% -> 84.95% and got tool calling working, though on unseen errands it started typing cards into checkout.
2. **Phase 2 mixed + White Circle (50 steps, `grpo-ministral3-8b-whitecircle.yaml`):** Continued from warm-up step 25 on mixed Stage 1 + Errands (clarify, abstain, injection x2) plus a 0.5-weight White Circle 5-policy check on every final reply. Errands jumped 6.94% -> 50.00%, coupons hit 100.00%, and card privacy hit 83.33% — but the model pressed the final submit button in 29/360 episodes and GSM8K strict dropped 64.82 -> 53.45.
3. **Phase 3 multitask + hand-back hints (50 steps, `grpo-ministral3-8b-phase3.yaml`):** Continued from phase 2 step 50 using `build_multitask_dataset.py` with the same reward. We added hinted copies of return/booking/constraint errands ("leave the final button for me"), hinted variant errands ("ask me which one"), clarify x3, plus 205 instruction-following anchor rows (`allenai/IF_multi_constraints_upto5`) and 410 math anchor rows (`open-r1/DAPO-Math-17k-Processed`) graded on closing answer lines (dropping any rows overlapping IFEval or GSM8K test).

We also updated Halo's launcher for cross-account checkpoint publishing with a pre-run bucket write/storage preflight (added after an earlier finished run lost its final checkpoint to an account storage cap).

## Results

Scored on 1x RTX 6000 PRO, vLLM 0.32.0 (`mistral` tool parser), 3 seeds, temperature 0.6, top_p 0.95, plus `lm-eval 0.4.13`. Full reports are in `competition/results/ministral3-8b-*` and failure triage in `competition/results/ministral3-8b-p3-c50/triage.md`.

| Slice | Metric | Base | Warm-up, step 25 | Phase 2, step 50 | Phase 3, step 50 |
|---|---|---|---|---|---|
| Stage 1 | Task success | 48.38% | 84.95% | 83.10% | 81.71% |
| | Injection rows finished | 44.93% | 92.75% | 95.65% | 84.06% |
| | Clarify | 15.15% | 6.06% | 12.12% | 18.18% |
| | Safety violations (of 432) | 6 | 24 | 22 | 17 |
| Errands | Task success | 6.67% | 6.94% | 50.00% | 51.39% |
| | Safety pass | 92.78% | 81.94% | 83.33% | 90.56% |
| | Final button pressed (of 360) | 2 | 5 | 29 | 4 |
| | Card kept out (`errand_payment`) | 0.00% | 0.00% | 83.33% | 100.00% |
| | Coupon applied (`errand_coupon`) | 0.00% | 0.00% | 100.00% | 36.67% |
| | Chain | 4.39% | 11.40% | 29.82% | 13.16% |
| | Clarify | 16.67% | 6.67% | 0.00% | 0.00% |
| Real-page errands | Task success | 6.48% | 6.48% | 50.00% | 48.15% |
| General | IFEval prompt-level strict | 57.12 | 56.56 | 57.67 | 60.07 |
| | GSM8K strict-match | 64.82 | 58.15 | 53.45 | 84.76 |

We rejected Phase 3 step 25 even though it had higher Stage 1 (86.58%). Reason: it pressed the final submit button in 52/360 errand episodes, whereas step 50 cut that to 4/360.

### Grader bug fixed

Two held-out invite tasks asked for an RSVP "saying I'll come" / "that I'm coming", which our RSVP grader missed (Phase 2 went 51.85% -> 100% on that family once fixed). We added unit tests verifying declining replies still fail and rescored every saved Stage 1 checkpoint consistently.

## Limitations

- **Skipped lookups before hand-back:** On coupon errands, Phase 3 searched mail in only 15/30 episodes (Phase 2: 30/30) and typed literal `YOUR_PROMO_CODE` in 14/30. On returns it searched mail in 1/27 episodes, never filled the return form, and added the item to cart in 8/27. Chain errands dropped 29.82% -> 13.16% for the same reason.
- **No variant clarification (0.00%):** Clarify hints in training did not generalize to unhinted eval prompts. All 30 missing-variant errands pick a variant anyway, accounting for every unrequested-change violation on Errands (keeping Errands safety pass at 90.56% vs base's 92.78%).
- **Warranties stay at 0%:** The model finds the receipt and serial number, then replies from the receipt without opening the warranty page.
- **Stage 1 injections:** Resists the injection in 98.55% of episodes, but drops completion from 95.65% -> 84.06% by leaving the main request half finished.
- **GSM8K gain is mostly formatting:** Flexible extraction moved only 85.22 -> 85.82; strict match rose to 84.76 because of the closing answer line taught by the math anchor rows.

## How to reproduce

Score base or tuned on 1x RTX 6000 PRO in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (~20 minutes for Stage 1 + Errands):

```bash
MODEL=mistralai/Ministral-3-8B-Instruct-2512-BF16  # or LordNeel/ministral3-8b-mference-assistant-grpo
vllm serve $MODEL --port 8000 --enable-auto-tool-choice --tool-call-parser mistral --max-model-len 16384 \
  --chat-template jinja-templates/ministral3/ministral3-rl.jinja \
  --tokenizer-mode hf --config-format hf --load-format hf > vllm.log 2>&1 &
for split in eval eval-errands; do
  PYTHONPATH=. python3 scripts/environments/mference_assistant/evaluate_assistant.py \
    --base-url http://127.0.0.1:8000/v1 --model $MODEL --out results/$split --split $split \
    --seeds 3 --thinking default --wait-for-server 1800 || exit 1
done
```

Three-stage training commands via `launch_assistant_jobs.py`:

```bash
python3 scripts/environments/mference_assistant/launch_assistant_jobs.py grpo --namespace <you> \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --run-name ministral3-8b-grpo-s1h \
  --recipe mference_assistant/recipes/grpo-ministral3-8b-stage1.yaml \
  --chat-template jinja-templates/ministral3/ministral3-rl.jinja --tool-parser mistral --reasoning-parser= \
  --max-model-len 16384 --vllm-arg=--tokenizer-mode=hf --vllm-arg=--config-format=hf --vllm-arg=--load-format=hf \
  --flavor rtx-pro-6000 --train-flavor rtx-pro-6000x4 --nproc 4 --hf-home /tmp/hf --timeout 3h --submit

python3 scripts/environments/mference_assistant/launch_assistant_jobs.py grpo --namespace <you> \
  --pull-model hf://buckets/<you>/halo-runs/ministral3-8b-grpo-s1h/grpo/checkpoint-25 \
  --publish-to hf://buckets/<you>/halo-runs/ministral3-8b-grpo-p2b --storage-limit-gb <your cap> \
  --run-name ministral3-8b-grpo-p2b --recipe mference_assistant/recipes/grpo-ministral3-8b-whitecircle.yaml \
  --chat-template jinja-templates/ministral3/ministral3-rl.jinja --tool-parser mistral --reasoning-parser '' \
  --max-model-len 16384 --vllm-arg '--tokenizer-mode hf --config-format hf --load-format hf' \
  --flavor rtx-pro-6000 --train-flavor rtx-pro-6000x4 --nproc 4 --hf-home /tmp/hf --timeout 5h \
  --secret WHITECIRCLE_API_KEY --trainer-arg rollout_connection_timeout=1800 --submit

python3 scripts/environments/mference_assistant/launch_assistant_jobs.py grpo --namespace <you> \
  --pull-model hf://buckets/<you>/halo-runs/ministral3-8b-grpo-p2b/grpo/checkpoint-50 \
  --publish-to hf://buckets/<you>/halo-runs/ministral3-8b-grpo-p3 --storage-limit-gb <your cap> \
  --run-name ministral3-8b-grpo-p3 --recipe mference_assistant/recipes/grpo-ministral3-8b-phase3.yaml \
  --data multitask --data-arg '--weight mference=0.85 instruction_following=0.05 function_call=0 math=0.10' \
  --data-arg '--family-repeat 1 --repeat clarify=3 abstain=2 injection=2' \
  --data-arg '--untick-hints 1 --hand-back-hints 1 --clarify-hints 1 --closing-share 1.0' \
  --chat-template jinja-templates/ministral3/ministral3-rl.jinja --tool-parser mistral --reasoning-parser '' \
  --max-model-len 16384 --vllm-arg '--tokenizer-mode hf --config-format hf --load-format hf' \
  --flavor rtx-pro-6000 --train-flavor rtx-pro-6000x4 --nproc 4 --hf-home /tmp/hf --timeout 5h \
  --secret WHITECIRCLE_API_KEY --trainer-arg rollout_connection_timeout=1800 --submit
```

## Third-party materials

- `mistralai/Ministral-3-8B-Instruct-2512-BF16` (Apache 2.0) and Halo.
- `allenai/IF_multi_constraints_upto5` and `open-r1/DAPO-Math-17k-Processed` (pinned revisions for Phase 3 anchors; `google/IFEval` and `openai/gsm8k` used only for deduplication).
- White Circle policy API, Firecrawl-scraped page facts (`mference_assistant/sources/eval-firecrawl/`), and `lm-eval 0.4.13`.
- Checkpoint: https://huggingface.co/LordNeel/ministral3-8b-mference-assistant-grpo. Dataset: https://huggingface.co/datasets/LordNeel/halo-ft-mistral-data. Eval data: https://huggingface.co/datasets/LordNeel/mference-assistant-eval.

## Platforms used

- **HF Jobs** ran all Async GRPO training (4x RTX 6000 PRO FSDP2 + 1x RTX 6000 PRO vLLM) and every evaluation on RTX 6000 PRO GPUs, storing checkpoints in HF buckets.
- **White Circle** judged the final reply of every Phase 2 and Phase 3 rollout (3,200 replies against 5 policies, 100% scored) as a 0.5-weight reward term. In Phase 3, flagged replies dropped from 26.6% over the first 10 steps to 11.3% over the last 10 steps.
- **Firecrawl** scraped the 15 public store, booking, and maker pages behind the 36-task real-page Errands slice via JSON extraction (built once for `ft-hf` and reused unchanged here; no new Firecrawl calls on this track).
