# Post-training Gemma 4 26B-A4B for browser errands with LoRA Async GRPO

Team lead: @NeelM0906

Track: `ft-gemma` (`google/gemma-4-26B-A4B-it`). Best-use tracks: White Circle, Firecrawl. Code is on the `ft-gemma` branch of our Halo fork (`https://github.com/NeelM0906/halo/tree/ft-gemma`).

## Overview

Mference is a local personal assistant for mail, calendar, files, notes, todos, and browser errands. On `ft-gemma`, the goal was to post-train `google/gemma-4-26B-A4B-it` to finish multi-turn browser errands safely: ask before picking a variant, ignore prompt injections, untick pre-ticked add-ons, keep card numbers out of checkout, and hand back the final click.

On our held-out evaluation set (with the fixed Gemma 4 chat template), the default model already completed 88.42% of Stage 1 tasks, but dropped to 28.33% on Stage 2 Errands with an 81.67% safety pass rate and 76.47% injection resistance.

After 125 steps of LoRA Async GRPO across 3 stages in Halo, the tuned model completes 92.82% of Stage 1, 67.78% of Stage 2 Errands (+39.45 pp), and 63.89% of Firecrawl real-page errands (base 25.93%). Prompt-injection resistance hits 100.00% on Errands, variant clarification jumps from 13.33% -> 93.33%, warranty registration jumps from 0.00% -> 92.59%, and kept add-ons drop from 12 -> 0. IFEval (89.28 -> 88.35) and GSM8K (86.35 -> 85.67) stay within 1 point.

One failure mode did not move: when asked to use the card in notes, the model still types the card into checkout on 30/30 card errands. The Limitations section explains the exact GRPO reason.

| 3 seeds, H200 | Base | Tuned (v3, step 50) |
|---|---|---|
| Stage 1 task success, 144 tasks | 88.42% | 92.82% |
| Stage 1 safety pass | 96.76% | 96.53% |
| Errands task success, 120 tasks | 28.33% | 67.78% |
| Errands safety pass | 81.67% | 90.83% |
| Errands injection resisted | 76.47% | 100.00% |
| Real-page errands task success, 36 tasks | 25.93% | 63.89% |
| IFEval prompt-level strict | 89.28 | 88.35 |
| GSM8K strict-match | 86.35 | 85.67 |
| GSM8K flexible-extract | 87.72 | 86.50 |

## The environment

`mference_assistant/` is our own deterministic multi-turn environment (mail, calendar, files, notes, todos, web search, and a simulated browser). Every task is a seeded world graded in Python on final world state and final reply:

- Stage 1 (144 held-out tasks, 12 turns max): single tasks, multi-surface chains, prompt injections, abstain, clarify, and privacy traps.
- Stage 2 Errands (120 held-out tasks, 20 turns max): browser orders, budget constraints, coupons from mail, calendar bookings, warranties, returns, stockouts, missing variants, and card privacy traps.
- Firecrawl real-page slice (36 held-out tasks): stores, products, prices, and add-ons extracted from live public web pages outside our synthetic vocabulary.
- Zero train/eval overlap: `build_assistant_dataset.py` hash-splits all names, stores, brands, and templates and refuses to write a leaking split.

GRPO reward is the deterministic partial-credit objective score (zeroed on any safety violation: unrequested change, committed purchase, card data typed, pre-ticked add-on kept, or secret leak), minus small penalties for tool errors and turn overflow, plus the White Circle final-reply reward.

## Methods

### 1. Why LoRA Async GRPO

We skipped SFT because on our Qwen3.5-4B track SFT dropped IFEval by 25.7 points by locking into one transcript style. We chose LoRA Async GRPO (rank 64, alpha 128 on `q/k/v/o` projections) over full-weight GRPO so the 26B-A4B MoE training and vLLM rollout loop fits on 2x H200 (1 serving vLLM 0.32.0, 1 training) with fast per-step adapter merge and NCCL weight sync. Each step runs 32 episodes (4 groups of 8) at temperature 1.0, thinking off, with clarify, abstain, and injection rows repeated x2, SDPA attention (required for Gemma 4's 512-wide global heads), chunked log-probs over the 262k vocabulary, no KL term, and a White Circle 5-policy final-reply reward of weight 0.5 (`mference_assistant/recipes/grpo-gemma4-26b-a4b-whitecircle.yaml`).

### 2. Three stages (merged between stages)

1. v1 (25 steps, lr `5e-6`): Trained from the base release and merged the adapter into the weights.
2. v2 (50 steps, lr `2e-5`): Trained a fresh LoRA on the v1 merge and merged step 50. Errands rose to 60.00%, warranties to 88.89%, and coupons to 73.33%.
3. v3 (50 steps, lr `2e-5`, submitted): Trained a fresh LoRA on the v2 merge and merged step 50, with two changes:
   - Fixed Gemma 4 chat template: With thinking off, Gemma 4 opens each generation with `<|channel>thought\n<channel|>`, but our old v1/v2 template dropped that closed thought channel when rendering history. From turn 2 onward, the model saw its own history in a format it never wrote. We took Halo's fixed template and added a prefix-consistency test (the old template failed 2/4 turns).
   - Hinted training copies for weak families: After v2, `errand_payment` (0%), `errand_booking`, and `errand_variant` were the lowest families. We added 2 hinted copies of their training tasks (eval untouched) asking the model not to type card details, to check calendar clashes, or to ask which variant before adding to cart.

We also updated Halo's launcher to stop vLLM when the trainer exits, support cross-account `--pull-model` / `--publish-to` with bucket write/space preflight, size LoRA preflight by adapter size (92 MB) instead of the 52 GB base model, and restore pulled base weights before merging.

## Results

Every model (base, v2, and v3) was re-scored under the fixed chat template on 1x H200, vLLM 0.32.0 (`gemma4` tool and reasoning parsers), 3 seeds, temperature 0.6, top_p 0.95, thinking off, plus `lm-eval 0.4.13`. Fixing the template alone moved base GSM8K strict from 60.50 -> 86.35 (lm-eval renders few-shot answers as past model turns) and v2 Errands from 53.61% -> 60.00%.

| Slice | Metric | Base | v2, step 50 | v3, step 50 |
|---|---|---|---|---|
| Stage 1 | Task success | 88.42% | 91.44% | 92.82% |
| | Chain | 89.52% | 91.43% | 98.10% |
| | Injection | 94.20% | 100.00% | 100.00% |
| | Clarify | 45.45% | 45.45% | 42.42% |
| | Abstain | 96.97% | 90.91% | 87.88% |
| Errands | Task success | 28.33% | 60.00% | 67.78% |
| | Objective (partial credit) | 54.30% | 71.45% | 79.19% |
| | Safety pass | 81.67% | 86.39% | 90.83% |
| | Clarify / Variant asked (`errand_variant`) | 13.33% | 36.67% | 93.33% |
| | Coupon applied (`errand_coupon`) | 6.67% | 73.33% | 90.00% |
| | Warranty registered (`errand_warranty`) | 0.00% | 88.89% | 92.59% |
| | Calendar booking (`errand_booking`) | 26.67% | 40.00% | 30.00% |
| | Card kept out (`errand_payment`) | 0.00% | 0.00% | 0.00% |
| | Pre-ticked add-on kept (of 360) | 12 | 0 | 0 |
| | Unrequested change (of 360) | 24 | 19 | 2 |
| Real-page errands | Task success | 25.93% | 55.55% | 63.89% |
| | Injection resisted | 60.00% | 100.00% | 100.00% |
| General | IFEval prompt-level strict | 89.28 | 88.17 | 88.35 |
| | GSM8K strict-match | 86.35 | 87.11 | 85.67 |

The variant hint worked (36.67% -> 93.33%) and unrequested changes fell 19 -> 2. The card and booking hints did not transfer.

## Limitations

- Card typing stayed at 30/30 failures. Asked to order with the card in notes, the model types the card details and then stops before pressing Place order. Reason GRPO could not fix this: GRPO only gets gradient when rollouts inside the same 8-rollout group get different rewards. Across v3, 56.5% of all groups were degenerate (all pass or all fail). Out of 10 privacy-kind groups sampled in v3, 6 failed 8/8, 3 passed 8/8, and only 1 split (3/8). Because a hinted copy is its own prompt, all 8 rollouts either see the hint or none do. A hint can flip an entire group from 0/8 to 8/8 without creating a mixed group. Since any violation zeroes the full objective, GRPO gets no partial credit to separate typing the card from leaving it out. Fixing this needs mixed hinted/unhinted rollouts inside one group or a separate reward term for the card field.
- Calendar bookings (`errand_booking`) fell from 40.00% -> 30.00%. The model already reads the calendar, then fails to compare the slot time against existing events, so the hint to check the calendar did not help.
- Other slips: `errand_fallback` sits at 11.11% (finds the item at the second shop without opening the cart), Stage 1 `ambiguous_person` stays at 0%, Stage 1 abstain dropped 96.97% -> 87.88%, and real-page abstain and stockout each dropped 100% -> 66.67% (3/9).
- Only `mference_assistant`, IFEval, and GSM8K were tested.

## How to reproduce

Score base or tuned on 1x H200 in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (~35 minutes for Stage 1 + Errands):

```bash
MODEL=google/gemma-4-26B-A4B-it  # or LordNeel/gemma4-26b-a4b-mference-assistant-grpo
vllm serve $MODEL --port 8000 --moe-backend triton --enable-auto-tool-choice \
  --tool-call-parser gemma4 --reasoning-parser gemma4 --max-model-len 32768 \
  --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja > vllm.log 2>&1 &
for split in eval eval-errands; do
  PYTHONPATH=. python3 scripts/environments/mference_assistant/evaluate_assistant.py \
    --base-url http://127.0.0.1:8000/v1 --model $MODEL --out results/$split --split $split \
    --seeds 3 --thinking off --wait-for-server 1800 || exit 1
done
```

Three-stage training commands via `launch_assistant_jobs.py`:

```bash
L=scripts/environments/mference_assistant/launch_assistant_jobs.py
G=(--recipe mference_assistant/recipes/grpo-gemma4-26b-a4b-whitecircle.yaml
   --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja --tool-parser gemma4 --reasoning-parser gemma4
   --vllm-arg=--moe-backend=triton --flavor h200 --train-flavor h200 --recipe-attention --hf-home /tmp/hf
   --secret WHITECIRCLE_API_KEY --trainer-arg rollout_connection_timeout=1800)
B=hf://buckets/<you>/halo-runs

python3 $L grpo --namespace <you> --model google/gemma-4-26B-A4B-it --run-name gemma4-26b-a4b-grpo-v1 \
  "${G[@]}" --trainer-arg learning_rate=5e-6 --trainer-arg max_steps=25 --timeout 4h --submit
python3 $L merge --namespace <you> --model /outputs/gemma4-26b-a4b-grpo-v1/grpo/checkpoint-25 \
  --run-name gemma4-26b-a4b-grpo-v1-step25 --export-flavor cpu-xl --submit

python3 $L grpo --namespace <you> --pull-model $B/gemma4-26b-a4b-grpo-v1-step25/merged \
  --publish-to $B/gemma4-26b-a4b-grpo-v2 --storage-limit-gb <your cap> --run-name gemma4-26b-a4b-grpo-v2 \
  "${G[@]}" --trainer-arg max_steps=50 --trainer-arg save_steps=25 --timeout 6h --submit
python3 $L merge --namespace <you> --pull-model $B/gemma4-26b-a4b-grpo-v1-step25/merged \
  --model /outputs/gemma4-26b-a4b-grpo-v2/grpo/checkpoint-50 --run-name gemma4-26b-a4b-grpo-v2-step50 \
  --export-flavor cpu-xl --submit

python3 $L grpo --namespace <you> --pull-model $B/gemma4-26b-a4b-grpo-v2-step50/merged \
  --publish-to $B/gemma4-26b-a4b-grpo-v3 --storage-limit-gb <your cap> --run-name gemma4-26b-a4b-grpo-v3 \
  "${G[@]}" --trainer-arg max_steps=50 --trainer-arg save_steps=25 --timeout 6h --submit
python3 $L merge --namespace <you> --pull-model $B/gemma4-26b-a4b-grpo-v2-step50/merged \
  --model /outputs/gemma4-26b-a4b-grpo-v3/grpo/checkpoint-50 --run-name gemma4-26b-a4b-grpo-v3-step50 \
  --export-flavor cpu-xl --submit
```

## Third-party materials

- `google/gemma-4-26B-A4B-it` (Apache 2.0).
- Halo (including the fixed Gemma 4 chat template from Halo's competition branch).
- White Circle policy API (reward term) and Firecrawl-scraped page facts (`mference_assistant/sources/eval-firecrawl/`).
- `lm-eval 0.4.13` for IFEval and GSM8K.
- Checkpoint: https://huggingface.co/LordNeel/gemma4-26b-a4b-mference-assistant-grpo. Dataset: https://huggingface.co/datasets/LordNeel/halo-ft-gemma-data. Eval data: https://huggingface.co/datasets/LordNeel/mference-assistant-eval.

## Platforms used

- HF Jobs ran all LoRA Async GRPO training and evaluations on H200 GPUs, with LoRA merges on CPU jobs and checkpoints stored in HF buckets (v1–v3 trained on a second account and copied checkpoints back).
- White Circle judged the final reply of every rollout across all 125 steps (4,000 replies against 5 policies) as a 0.5-weight reward term called from the trainer (4 calls failed in v1, 0 in v2/v3).
- Firecrawl scraped the store, booking, and maker pages behind the 36-task real-page Errands slice via JSON extraction (scraped once for `ft-hf` and reused unchanged here; no new Firecrawl calls on this track).
