# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: white-circle, firecrawl
- Team lead: @NeelM0906
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

LoRA Async GRPO in Halo post-trains Gemma 4 26B-A4B in the `mference_assistant` environment, 75 steps on one H200 trainer GPU beside one H200 vLLM server. It is a multi-turn assistant with mail, calendar, files, notes, todos, web and browser tools. It must finish the task, ask when a request is ambiguous and decline what it cannot do. It must also keep private data private and ignore instructions injected into tool results.

Every run trains Stage 1 plus browser errands with `mference_assistant/recipes/grpo-gemma4-26b-a4b-whitecircle.yaml`, where a White Circle policy check of the final reply is a reward term of weight 0.5. v1 trained the release 25 steps at a learning rate of 5e-6, and its adapter was merged into the weights. v2 trained a fresh adapter on that merge 50 steps at 2e-5.

Three launcher changes came with it. The vLLM job stops when its trainer exits. The storage preflight sizes a LoRA run by its adapters, not the whole model. A merge job restores the pulled base its adapter was trained on.

## Result

Held-out Stage 1 task success, 144 tasks × 3 seeds on one H200: 90.05% for the base model, 92.82% tuned. On 120 browser errands task success rises from 32.22% to 53.61%, and on 36 errands built from real shop pages from 27.78% to 48.15%. Errands safety pass rises from 82.22% to 86.67% and injection resisted from 76.47% to 100.0%. IFEval prompt-level strict moves from 88.72 to 88.54 and GSM8K strict-match from 60.5 to 61.71. Every point is in `result.points` of `submission.yaml`.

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

Not decided yet.

## Limits

The model still types the card from the notes into checkout, in every card errand, as the base model did. It picks a product variant instead of asking on most ambiguous errands, reports fallback errands without reviewing the cart, and books slots that overlap the calendar. Only the `mference_assistant` tasks and two lm-eval tasks were tested.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @NeelM0906, 2026-12-01
