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

Async GRPO trains Ministral-3-8B in the `mference_assistant` environment. It is a multi-turn assistant with mail, calendar, files, notes, todos, web and browser tools. It must finish the task, ask when a request is ambiguous and decline what it cannot do. It must also keep private data private and ignore instructions injected into tool results. A White Circle policy check of the final reply is a reward term. The environment, recipes, dataset builder, launcher and evals live in `mference_assistant/` and `scripts/environments/mference_assistant/`.

Work in progress: no result is measured yet.

## Result

Not measured yet.

## How to reproduce

```bash
# filled once the eval command and the checkpoint are fixed
```

## What it builds on

Not decided yet.

## Limits

Not measured yet.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @NeelM0906, 2026-12-01
