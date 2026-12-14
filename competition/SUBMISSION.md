# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: white-circle, firecrawl
- X post: https://x.com/LeeNArtim/status/2132323611520233946
- Team lead: @NeelM0906
- Branch of the public fork that holds the final code: ft-mistral

## What changed and why

Three stages of Async GRPO in Halo post-train Ministral-3-8B in the `mference_assistant` environment, 125 steps on four RTX 6000 PRO trainer GPUs. It is a multi-turn assistant with mail, calendar, files, notes, todos, web and browser tools. It must finish the task, ask when a request is ambiguous and decline what it cannot do. It must also keep private data private and ignore instructions injected into tool results.

A 25-step warm-up on Stage 1 alone (`mference_assistant/recipes/grpo-ministral3-8b-stage1.yaml`) is followed by 50 steps on Stage 1 plus browser errands (`mference_assistant/recipes/grpo-ministral3-8b-whitecircle.yaml`), where a White Circle policy check of the final reply is a reward term of weight 0.5. A third stage of 50 steps (`mference_assistant/recipes/grpo-ministral3-8b-phase3.yaml`) keeps that reward. Its data adds hinted copies of the errands that should end in a hand-back or a question, and mixes in instruction-following rows and math rows graded on a closing answer line. All three use beta 0.01 and a learning rate of 5e-7.

Three code changes came with it. The launcher can train on one account and publish every checkpoint to a bucket another account owns, behind a preflight that checks the bucket takes writes and has room. The multi-task builder writes the hint copies and the closing-line math rows. The RSVP grader now accepts "I'll come" and "I'm coming", the wordings its own held-out prompts ask for.

## Result

Held-out Stage 1 task success, 144 tasks × 3 seeds on one RTX 6000 PRO: 48.38% for the base model, 81.71% tuned. On 120 browser errands task success rises from 6.67% to 51.39%, and on 36 errands built from real shop pages from 6.48% to 48.15%. IFEval prompt-level strict moves from 57.12 to 60.07, GSM8K strict-match from 64.82 to 84.76 and flexible-extract from 85.22 to 85.82. Every point is in `result.points` of `submission.yaml`.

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

Halo at `base_commit` and the base model. The third stage also draws rows from two public datasets, `allenai/IF_multi_constraints_upto5` and `open-r1/DAPO-Math-17k-Processed`, named in `notes`. `builds_on` is empty.

## Limits

The third stage traded lookups for restraint. On coupon errands the model searches mail for the code in 15 of 30 episodes and types the placeholder `YOUR_PROMO_CODE` in 14, so `errand_coupon` falls from 100.00% at phase 2 to 36.67%. Errands chain tasks fall from 29.82% to 13.16%. Return errands stay at 0: it rarely looks up the order and never fills the form. The clarify hints did not carry over to unhinted prompts, so the model picks a product variant instead of asking in all 30 variant errands. Clarify scores 0 on Errands, and Errands safety pass, 90.56%, stays below the base model's 92.78%. Warranty registration stays at 0. The GSM8K gain is the closing answer line, since flexible extraction barely moves. Only the `mference_assistant` tasks and two lm-eval tasks were tested.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @NeelM0906, 2026-12-01
