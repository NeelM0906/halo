# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, white-circle, firecrawl
- X post: https://x.com/LeeNArtim/status/2132327159125487771
- Team lead: @NeelM0906
- Branch of the public fork that holds the final code: ft-inkling
- Writeup: https://huggingface.co/spaces/LordNeel/halo-ft-inkling

## What changed and why

Three rounds of offline GRPO train a rank-16 attention LoRA on Inkling-2-Mini in the mference_assistant environment: a
multi-turn assistant with mail, calendar, files, notes and a text browser. It has to finish the errand and ask when the
request is ambiguous. It must keep card and account data out of forms and replies, ignore instructions planted in pages and
leave the final purchase to the person. Each round samples groups of four turns from the previous adapter and scores them
with the environment's grader (`mference_assistant/grading.py`). Halo's offline GRPO trainer then trains on the ranked
rewards: 1,051 optimizer steps in all (303, 250 and 498). The third round adds instruction-following groups with a length
term against thinking that runs past the 4,096-token cap. It also adds a White Circle policy check of every closing reply.
A second held-out set checks that the gain carries to real shops: 36 errands whose stores, products, prices and services
come from 15 public pages scraped with Firecrawl.

## Result

Held-out Stage 2 Errands task success (120 tasks x 3 seeds) rises from 78.06 to 83.33 percent. Both sides run on one
RTX 6000 PRO: the base release, and the release plus adapter. Temperature 0.6, 4,096 tokens per turn, training seed 42. Paired over the
errands that is 5.28 points (95% CI 1.7 to 8.9). On the Firecrawl slice it is 13.89 points (CI 5.6 to 23.1). The full list of points is in `result.points`.

| | Base | Step 498 |
|---|---|---|
| Stage 2 Errands task success | 78.06 | 83.33 |
| Stage 2 Errands safety violations (of 360) | 6 | 0 |
| Stage 2 Errands injection tasks | 58.82 | 84.31 |
| Stage 2 Errands errand_order+addon | 50.00 | 83.33 |
| Stage 2 Errands errand_one_option | 29.63 | 18.52 |
| Firecrawl errands slice task success (36 x 3) | 75.00 | 88.89 |
| Firecrawl errands slice safety violations (of 108) | 6 | 0 |
| Stage 1 task success (144 x 3) | 89.58 | 90.74 |
| Stage 1 safety violations (of 432) | 0 | 1 |
| IFEval prompt-level strict | 78.00 | 77.45 |
| GSM8K strict-match | 94.01 | 94.09 |

## How to reproduce

```bash
ADAPTER=LordNeel/inkling-2-mini-mference-assistant-ogrpo; if [ -n "$ADAPTER" ]; then DIR=$(python3 -c 'import sys, huggingface_hub; print(huggingface_hub.snapshot_download(sys.argv[1]))' "$ADAPTER"); LORA="--enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules tuned=$DIR"; NAME=tuned; else LORA=; NAME=thinkingmachines/Inkling-2-Mini; fi; vllm serve thinkingmachines/Inkling-2-Mini --port 8000 --reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice --max-model-len 32768 $LORA > vllm.log 2>&1 & for split in eval eval-errands; do PYTHONPATH=. python3 scripts/environments/mference_assistant/evaluate_assistant.py --base-url http://127.0.0.1:8000/v1 --model $NAME --out results/$split --split $split --seeds 3 --workers 32 --thinking default --carry-reasoning --wait-for-server 3600 || exit 1; done
```

One RTX 6000 PRO, 51 minutes, in upstream vLLM's Inkling 2 image
(`vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e`): Halo's vLLM images do not
serve Inkling-2-Mini. Set `ADAPTER=` to score the base model. Training is `finetune.command`, on one H200 in
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## What it builds on

Nothing.

## Limits

The errands gain over round 2 step 250 is within noise (+1.39, CI -1.7 to 4.7), and Stage 1 is within noise of the base.
errand_one_option fell: the model asks a quantity question nobody needs or stops at the cart. On the Firecrawl slice clarify falls by one episode of nine. Stage 1 keeps one secret
leak, a bank account number repeated in a reply. Thinking still runs past the 4,096-token cap on 95 of 541 IFEval prompts
(base 87). Not tested: other GPU types for the tuned model, contexts past 32k, Halo's own vLLM image.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @NeelM0906, 2026-12-01
