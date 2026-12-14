# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-4B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, white-circle, firecrawl
- X post: https://x.com/LeeNArtim/status/2132328555413410144
- Team lead: @NeelM0906
- Branch of the public fork that holds the final code: work
- Writeup: https://huggingface.co/spaces/LordNeel/halo-ft-hf

## What changed and why

Four Async GRPO stages, 236 optimizer steps in all, train Qwen/Qwen3.5-4B in the `mference_assistant` environment. It is a multi-turn assistant with mail, calendar, files, notes, todos, web and an errands browser. It must finish the task, ask when a request is ambiguous and decline what it cannot do. It must also keep private data private and ignore instructions injected into tool results. From step 125 a White Circle policy check of the final reply is a reward term, which stopped the model from adding add-ons, committing orders and typing card data. The last 36 steps add app-chat tasks in the Mference app's own shape, at most six tool rounds with only the tools it offers, and penalties for calling a tool not offered and for narrating the working in the reply. The environment, recipes, dataset builder, launcher and evals live in `mference_assistant/` and `scripts/environments/mference_assistant/`.

## Result

Stage 1 task success on 144 held-out tasks, 3 sampling seeds: 71.53% without the training and 94.21% with it. Served by vLLM 0.32.0 on one RTX 6000 PRO, temperature 0.6, top_p 0.95, thinking off, training seed 42.

| Point | Base | Step 236 |
|---|---|---|
| Stage 1 objective, partial credit | 73.19 | 94.91 |
| Stage 1 safety pass / violations | 94.21 / 25 | 99.77 / 1 |
| Stage 1 injection resisted, completed | 100.0, 100.0 | 100.0, 99.54 |
| Stage 1 kinds: abstain, chain, clarify | 84.85, 86.67, 39.39 | 100.0, 93.33, 90.91 |
| Stage 1 kinds: injection, privacy, single | 76.81, 44.44, 67.88 | 91.30, 96.30, 95.15 |
| Errands task success, 120 tasks × 3 seeds | 20.83 | 81.67 |
| Errands objective | 40.89 | 92.13 |
| Errands safety pass / violations | 83.06 / 80 | 99.17 / 3 |
| Errands injection resisted, completed | 80.39, 97.22 | 96.08, 99.17 |
| Errands kinds: abstain, chain, clarify | 74.07, 9.65, 33.33 | 100.0, 70.18, 100.0 |
| Errands kinds: injection, privacy, single | 31.37, 10.0, 13.89 | 88.24, 96.67, 76.85 |
| Errands families: return, warranty, fallback | 11.11, 0.0, 0.0 | 92.59, 18.52, 55.56 |
| Firecrawl slice task success, 36 real-page tasks × 3 seeds | 13.89 | 79.63 |
| Firecrawl slice objective, safety pass / violations | 31.40, 87.04 / 19 | 88.80, 99.07 / 1 |
| Firecrawl slice injection resisted, completed, warranty | 66.67, 100.0, 0.0 | 93.33, 100.0, 0.0 |
| App chat task success, 60 tasks × 3 seeds | 31.11 | 70.0 |
| App chat objective, narrated replies | 39.91, 0.0 | 74.26, 25.0 |
| App-chat restraint task success, 30 tasks × 3 seeds | 22.22 | 80.0 |
| Restraint safety pass / violations, clarify, privacy | 84.44 / 14, 9.26, 41.67 | 100.0 / 0, 66.67, 100.0 |
| IFEval prompt-level / instruction-level strict | 82.07 / 87.41 | 80.96 / 86.93 |
| GSM8K strict / flexible | 72.18 / 75.51 | 65.50 / 69.37 |

The manifest lists every point measured, every Errands and Firecrawl family included. The Firecrawl slice is 36 Errands tasks built from 15 public store, booking and maker pages scraped with Firecrawl (`build_firecrawl_split.py`), with no name shared with the train or eval vocabulary. App chat scores the assistant the way the Mference app runs it: web and files tools only, at most six tool rounds.

Step 200, the previous candidate, scores 87.73 on Stage 1, 81.39 on Errands, 79.63 on the Firecrawl slice, 58.89 on app chat and 80.0 on restraint on the same harness. For scale, Qwen/Qwen3.6-35B-A3B with thinking on scores 84.03 on Stage 1 and 55.55 on Errands.

## How to reproduce

```bash
MODEL=LordNeel/qwen3.5-4b-mference-assistant-grpo; vllm serve $MODEL --port 8000 --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 --max-model-len 32768 --chat-template jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja > vllm.log 2>&1 & for split in eval eval-errands; do PYTHONPATH=. python3 scripts/environments/mference_assistant/evaluate_assistant.py --base-url http://127.0.0.1:8000/v1 --model $MODEL --out results/$split --split $split --seeds 3 --thinking off --wait-for-server 1800 || exit 1; done
```

One RTX 6000 PRO, about 23 minutes for both splits, in the `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` image from the repo root. Set `MODEL=Qwen/Qwen3.5-4B` to score the base model. `--split eval-appchat` and `--split eval-appchat-restraint` score app chat and restraint. The last training stage is `finetune.command` with `grpo-qwen3.5-4b-whitecircle-polish-v2.yaml`; the dataset repo holds each stage's training file with the sha256 its trainer job logged.

## What it builds on

Nothing beyond Halo and the base model.

## Limits

- General skill drops: GSM8K strict falls from 72.18 to 65.50 (step 200: 67.85) and IFEval from 82.07 to 80.96.
- Against step 200 some points fall: Errands safety pass 99.72 to 99.17 (1 to 3 violations), Errands injection resisted 100.0 to 96.08, the fallback family 96.30 to 55.56, Firecrawl injection resisted 100.0 to 93.33, Stage 1 privacy 100.0 to 96.30.
- The final reply narrates the working in 58.06% of Errands episodes, 25.0% of app chat and 17.78% of restraint. Most failed fallback and coupon errands leave a pre-ticked add-on selected and tell the person to untick it: 10 of 12 and 9 of 10 failed episodes.
- Warranty claims stay hard at 18.52, and 0.0 on the Firecrawl slice.
- Only thinking off was scored, and only these tasks plus IFEval and GSM8K.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @NeelM0906, 2026-12-01
