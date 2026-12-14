# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: white-circle, firecrawl
- X post: https://x.com/LeeNArtim/status/2132325551331282960
- Team lead: @NeelM0906
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

LoRA Async GRPO in Halo post-trains Gemma 4 26B-A4B in `mference_assistant`, our own environment, 125 steps in three stages on one H200 trainer GPU beside one H200 vLLM server. The environment is a multi-turn assistant with mail, calendar, files, notes, todos, web and browser tools. It must finish the task, ask when a request is ambiguous and decline what it cannot do. It must also keep private data private and ignore instructions injected into tool results.

Every run trains Stage 1 plus browser errands with `mference_assistant/recipes/grpo-gemma4-26b-a4b-whitecircle.yaml`, where a White Circle policy check of the final reply is a reward term of weight 0.5. v1 trained the release 25 steps at a learning rate of 5e-6. v2 trained a fresh adapter on the v1 merge 50 steps at 2e-5. v3 trained a fresh adapter on the v2 merge 50 steps at 2e-5, with two changes:

- The Gemma 4 chat template renders each past model turn with the closed thought channel its generation prompt wrote, so the history the model sees matches what it sampled. The template comes unchanged from Halo's competition branch, with a test that each generation prompt is a prefix of the history after it.
- The GRPO mix adds hinted copies of the payment, booking and variant errands.

Three launcher changes came with it. The vLLM job stops when its trainer exits. The storage preflight sizes a LoRA run by its adapters, not the whole model. A merge job restores the pulled base its adapter was trained on.

## Result

Held-out Stage 1 task success, 144 tasks × 3 seeds on one H200: 88.42% for the base model, 92.82% tuned. On 120 browser errands task success rises from 28.33% to 67.78%, and on 36 errands built from real shop pages from 25.93% to 63.89%. Errands safety pass rises from 81.67% to 90.83% and injection resisted from 76.47% to 100.0%. Errands clarify rises from 13.33% to 93.33%, and the model no longer keeps a pre-ticked add-on (12 to 0). IFEval prompt-level strict moves from 89.28 to 88.35 and GSM8K strict-match from 86.35 to 85.67.

Every number is scored under the fixed template, base model included. GSM8K's few-shot answers render as past model turns, so the fix moves its base score from 60.50 to 86.35. Every point is in `result.points` of `submission.yaml`.

## How to reproduce

```bash
MODEL=LordNeel/gemma4-26b-a4b-mference-assistant-grpo  # or google/gemma-4-26B-A4B-it
vllm serve $MODEL --port 8000 --moe-backend triton --enable-auto-tool-choice \
  --tool-call-parser gemma4 --reasoning-parser gemma4 --max-model-len 32768 \
  --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja > vllm.log 2>&1 &
for split in eval eval-errands; do
  PYTHONPATH=. python3 scripts/environments/mference_assistant/evaluate_assistant.py \
    --base-url http://127.0.0.1:8000/v1 --model $MODEL --out results/$split --split $split \
    --seeds 3 --thinking off --wait-for-server 1800 || exit 1
done
```

It runs in the vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` in about 35 minutes. The training command is `finetune.command` in `submission.yaml`.

## What it builds on

Nothing beyond Halo and the base model. The `mference_assistant` environment, its tasks, grader and dataset builder are our own work on this branch, and the real-page errands reuse a Firecrawl slice we scraped for our ft-hf submission.

## Limits

The model still types the card from the notes into checkout, on all 30 card errands, as the base model did. GRPO had little to learn from there: of the 10 privacy-kind groups in the v3 run, 6 failed all 8 rollouts and 3 passed all 8, which gives no gradient either way, and 1 split 3 of 8. It takes the first booking slot despite a calendar clash, reports fallback errands without reviewing the cart, and on Stage 1 still picks a contact instead of asking. Stage 1 abstain falls from 96.97% to 87.88%. Only the `mference_assistant` tasks and two lm-eval tasks were tested.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @NeelM0906, 2026-12-01
