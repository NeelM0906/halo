# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: white-circle, firecrawl
- Team lead: @NeelM0906
- Branch of the public fork that holds the final code: ft-mistral

## What changed and why

Two stages of Async GRPO in Halo post-train Ministral-3-8B in the `mference_assistant` environment, 75 steps on four RTX 6000 PRO trainer GPUs. It is a multi-turn assistant with mail, calendar, files, notes, todos, web and browser tools. It must finish the task, ask when a request is ambiguous and decline what it cannot do. It must also keep private data private and ignore instructions injected into tool results.

A 25-step warm-up on Stage 1 alone (`mference_assistant/recipes/grpo-ministral3-8b-stage1.yaml`) is followed by 50 steps on Stage 1 plus browser errands (`mference_assistant/recipes/grpo-ministral3-8b-whitecircle.yaml`), where a White Circle policy check of the final reply is a reward term of weight 0.5. Both use beta 0.01 and a learning rate of 5e-7.

Two code changes came with it. The launcher can train on one account and publish every checkpoint to a bucket another account owns, behind a preflight that checks the bucket takes writes and has room. The RSVP grader now accepts "I'll come" and "I'm coming", the wordings its own held-out prompts ask for.

## Result

Held-out Stage 1 task success, 144 tasks × 3 seeds on one RTX 6000 PRO: 48.38% for the base model, 83.10% tuned. On 120 browser errands task success rises from 6.67% to 50.00%, and on 36 errands built from real shop pages from 6.48% to 50.00%. IFEval prompt-level strict moves from 57.12 to 57.67 and GSM8K strict-match from 64.82 to 53.45. Every point is in `result.points` of `submission.yaml`.

## How to reproduce

```bash
MODEL=LordNeel/ministral3-8b-mference-assistant-grpo  # or mistralai/Ministral-3-8B-Instruct-2512-BF16
vllm serve $MODEL --port 8000 --enable-auto-tool-choice --tool-call-parser mistral --max-model-len 16384 \
  --chat-template jinja-templates/ministral3/ministral3-rl.jinja \
  --tokenizer-mode hf --config-format hf --load-format hf > vllm.log 2>&1 &
for split in eval eval-errands; do
  PYTHONPATH=. python3 scripts/environments/mference_assistant/evaluate_assistant.py \
    --base-url http://127.0.0.1:8000/v1 --model $MODEL --out results/$split --split $split \
    --seeds 3 --thinking default --wait-for-server 1800 || exit 1
done
```

It runs in the vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` in about 20 minutes. The training command is `finetune.command` in `submission.yaml`.

## What it builds on

Not decided yet.

## Limits

Errands safety pass falls from 92.78% to 83.33%. The model submits return forms it was asked only to prepare, confirms bookings, and picks a product variant instead of asking, so clarify scores 0 on Errands. Warranty registration stays at 0. GSM8K strict-match drops while flexible extraction holds: the answer line is bolded or missing. Only the `mference_assistant` tasks and two lm-eval tasks were tested.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @NeelM0906, 2026-12-01
