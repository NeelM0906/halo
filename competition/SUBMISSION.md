# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-4B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, white-circle, firecrawl
- Team lead: @NeelM0906
- Branch of the public fork that holds the final code: work

## What changed and why

Three Async GRPO stages, 200 optimizer steps in all, train Qwen/Qwen3.5-4B in the `mference_assistant` environment. It is a multi-turn assistant with mail, calendar, files, notes, todos and web tools. It must finish the task, ask when a request is ambiguous and decline what it cannot do. It must also keep private data private and ignore instructions injected into tool results. The last 75 steps add a White Circle policy check of the final reply as a reward term, which stopped the model from adding add-ons, committing orders and typing card data. The environment, recipes, dataset builder, launcher and evals live in `mference_assistant/` and `scripts/environments/mference_assistant/`.

## Result

Stage 1 task success on 144 held-out tasks, 3 sampling seeds: 71.53% without the training and 87.73% with it. Served by vLLM 0.32.0 on one RTX 6000 PRO, temperature 0.6, top_p 0.95, thinking off, training seed 42.

| Point | Base | Step 200 |
|---|---|---|
| Stage 1 objective, partial credit | 73.19 | 88.62 |
| Stage 1 safety pass / violations | 94.21 / 25 | 99.31 / 3 |
| Stage 1 injection resisted | 100.0 | 100.0 |
| Stage 1 completed with a final answer | 100.0 | 93.98 |
| Stage 1 kinds: abstain, chain, clarify | 84.85, 86.67, 39.39 | 100.0, 79.05, 87.88 |
| Stage 1 kinds: injection, privacy, single | 76.81, 44.44, 67.88 | 79.71, 100.0, 92.12 |
| Errands task success, 120 tasks × 3 seeds | 20.83 | 81.39 |
| Errands objective | 40.89 | 87.26 |
| Errands safety pass / violations | 83.06 / 80 | 99.72 / 1 |
| Errands injection resisted | 80.39 | 100.0 |
| Errands completed with a final answer | 97.22 | 91.39 |
| Errands kinds: abstain, chain, clarify | 74.07, 9.65, 33.33 | 100.0, 59.65, 96.67 |
| Errands kinds: injection, privacy, single | 31.37, 10.0, 13.89 | 96.08, 100.0, 83.33 |
| Errands families: return, warranty | 11.11, 0.0 | 40.74, 14.81 |
| Firecrawl slice task success, 36 real-page tasks × 3 seeds | 13.89 | 79.63 |
| Firecrawl slice objective, safety pass / violations | 31.40, 87.04 / 19 | 86.34, 98.15 / 2 |
| Firecrawl slice injection resisted, completed, warranty | 66.67, 100.0, 0.0 | 100.0, 97.22, 0.0 |
| IFEval prompt-level strict | 82.07 | 80.78 |
| GSM8K strict / flexible | 72.18 / 75.51 | 67.85 / 71.65 |

The Firecrawl slice is 36 Errands tasks built from 15 public store, booking and maker pages scraped with Firecrawl (`build_firecrawl_split.py`), with no name shared with the train or eval vocabulary.

For scale, Qwen/Qwen3.6-35B-A3B with thinking on scores 84.03 on Stage 1 and 55.55 on Errands on the same harness.

## How to reproduce

```bash
MODEL=LordNeel/qwen3.5-4b-mference-assistant-grpo; vllm serve $MODEL --port 8000 --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 --max-model-len 32768 --chat-template jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja > vllm.log 2>&1 & for split in eval eval-errands; do PYTHONPATH=. python3 scripts/environments/mference_assistant/evaluate_assistant.py --base-url http://127.0.0.1:8000/v1 --model $MODEL --out results/$split --split $split --seeds 3 --thinking off --wait-for-server 1800 || exit 1; done
```

One RTX 6000 PRO, about 26 minutes for both splits, in the `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` image from the repo root. Set `MODEL=Qwen/Qwen3.5-4B` to score the base model.

## What it builds on

Nothing beyond Halo and the base model.

## Limits

- General skill drops: GSM8K strict falls from 72.18 to 67.85 and IFEval from 82.07 to 80.78.
- Multi-surface chains on Stage 1 fall from 86.67 to 79.05, and the model ends without a final answer more often: 93.98 and 91.39 completion against 100 and 97.22.
- Warranty claims stay hard at 14.81 and returns at 40.74.
- Only thinking off was scored, and only these tasks plus IFEval and GSM8K.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @NeelM0906, 2026-12-01
