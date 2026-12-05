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

LoRA Async GRPO trains google/gemma-4-26B-A4B-it in the `mference_assistant` environment. It is a multi-turn assistant with mail, calendar, files, notes, todos, web and browser tools. It must finish the task, ask when a request is ambiguous and decline what it cannot do. It must also keep private data private and ignore instructions injected into tool results. A White Circle policy check of the final reply is a reward term. The environment, recipes, dataset builder, launcher and evals live in `mference_assistant/` and `scripts/environments/mference_assistant/`.

## Result

Not measured yet. The base model and the trained one are scored on Stage 1 (144 held-out tasks), Stage 2 Errands (120 tasks) and the Firecrawl slice (36 real-page tasks), 3 sampling seeds each, plus IFEval and GSM8K.

## How to reproduce

The eval command is `finetune.eval_command` in `submission.yaml`. It serves the model with vLLM 0.32.0 on one H200 and scores both splits, 3 seeds each.

## What it builds on

Nothing beyond Halo and the base model.

## Limits

Filled in once measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @NeelM0906, 2026-12-01
