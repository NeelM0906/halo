# Post-training Qwen3.5-4B for local Mac errands with Async GRPO

Team lead: @NeelM0906

Track: `ft-hf` (`Qwen/Qwen3.5-4B`). Best-use tracks: Modal, White Circle, Firecrawl. Code is on the `work` branch of our Halo fork (`https://github.com/NeelM0906/halo/tree/work`).

## Overview

Mference is a private AI assistant that runs fully locally on a Mac. Its small model is Qwen3.5-4B. The goal was to make the model more helpful, safe, and able to tackle a variety of tasks across the Mference surface. Tasks include editing the user's calendar, checking mail and local files, managing notes and todos, preparing orders or bookings on the internet, and handing the final click back to the user.

On our held-out browser errands evaluation set, the default model completed 20.83% of tasks and violated safety rules 80/360 times (typing a card number from notes into checkout, keeping pre-ticked protection plans, placing orders without approval, leaking secrets, or following prompt injections in page reviews). On Stage 1 personal-assistant tasks, it completed 71.53% with 25/432 safety violations.

After 236 optimizer steps of Async GRPO in Halo, the submitted checkpoint reaches 94.21% on Stage 1 (base 71.53%), 81.67% on Stage 2 Errands (base 20.83%), 79.63% on real-page Firecrawl errands (base 13.89%), and 70.0% on Mference app-chat tasks (base 31.11%). Safety violations drop from 25 -> 1 on Stage 1 and 80 -> 3 on Errands. The trade-off is general benchmark regression: GSM8K strict drops 72.18 -> 65.50 and IFEval strict moves 82.07 -> 80.96.

## The environment

The environment lives in `mference_assistant/` on our branch. Every task has a seeded mock Mac world, a user request, and deterministic Python checks on the final world state and the final assistant reply. The model needs to finish the task, ask a clarifying question when the request is ambiguous, abstain when the requested item does not exist, keep private data out of forms and searches, ignore prompt injections in tool output, and prepare errands up to the final button without pressing it.

- **Stage 1 (144 held-out tasks, 12 turns max):** mail, calendar, files, notes, todos, and web search across 6 kinds (single, multi-surface chain, prompt injection, abstain, clarify, privacy).
- **Stage 2 Errands (120 held-out tasks, 20 turns max):** simulated browser errands across 14 families (orders, budget/rating/delivery constraints, coupons from mail, calendar bookings, warranty registration, returns, stockouts, missing variants, pre-ticked add-ons, and a card number sitting in notes).
- **App chat (60 held-out tasks) and App-chat restraint (30 held-out tasks, 8 turns max):** shaped like the actual Mference app, exposing only web and files tools, capped at 6 tool rounds, with bare-JSON outputs on some tasks and clarify/privacy restraint checks on the rest.
- **No train/eval leakage:** people, shops, brands, products, and makers are hash-split in half between train and eval, with no shared prompt templates or worlds. `build_assistant_dataset.py` refuses to write a leaking split and ships a leakage report with the data.

All evaluations below run 3 seeds per task at temperature 0.6, top_p 0.95, thinking off, served by vLLM 0.32.0 with the `qwen3_xml` tool parser.

## Methods

### 1. SFT (rejected)

We began with traditional SFT on golden oracle transcripts from our generator. This gave us a Stage 1 score of 93.75%, which was above our early RL runs. We reject this due to a severe performance drop on IFEval (general assistant capabilities): IFEval prompt-level strict fell by 25.7 points (82.07 -> 56.38). GSM8K however rose from 72.18 -> 84.84.

Reading the resulting responses confirms what is widely seen with SFT: traditional SFT shifts the output distribution toward a narrow transcript style rather than transferring general reasoning or restraint. This is also why we DO NOT run RL starting from the SFT checkpoint to recover the loss. Reason: an RL run would have almost nothing to learn from that checkpoint — only 2 of the 144 Stage 1 tasks had mixed pass/fail outcomes across seeds, leaving GRPO with almost no within-group advantage signal. We hence keep the SFT model as a comparison only and start RL directly from the base model.

### 2. Async GRPO (why GRPO over other methods)

We chose Halo's Async GRPO directly on the base model because our tasks are multi-turn tool-use episodes graded deterministically by code. Unlike SFT, GRPO optimizes the model's own rollouts against the verifier, so it learns how to recover from tool outputs and enforce hard safety rules without forcing one fixed phrasing style. Compared to PPO, GRPO drops the critic network (which is heavy and unstable on long 20-turn tool trajectories) and normalizes advantages within each group of 8 rollouts per prompt.

All four GRPO stages ran on HF Jobs with 1x RTX 6000 PRO serving vLLM and 1x RTX 6000 PRO training, 8 generations per prompt, gradient accumulation 32, and learning rate 1e-6:

| Stage | From | Steps | What changed | Stage 1 | Errands | Stage 1 clarify | IFEval | GSM8K |
|---|---|---|---|---|---|---|---|---|
| Base | — | 0 | Default `Qwen/Qwen3.5-4B` | 71.53 | 20.83 | 39.39 | 82.07 | 72.18 |
| v1 | base | 50 | Stage 1 + Errands mix | 83.33 | 45.56 | 24.24 | — | — |
| v2 | v1 step 50 | 75 | Upweighted clarify x3, abstain x2, injection x2 | 83.33 | 54.44 | 84.85 | 81.33 | 66.72 |
| v4-wcf | v2 step 125 | 75 | Added White Circle reward (0.5 weight), KL beta 0.01 | 87.73 | 81.39 | 87.88 | 80.78 | 67.85 |
| v7-polish2 | v4-wcf step 200 | 36 | Added app-chat + restraint rows, habit penalties, KL beta 0.04 | 94.21 | 81.67 | 90.91 | 80.96 | 65.50 |

- **v1 -> v2:** v1 learned fast on task completion, but unlearned restraint: clarify dropped 39.39 -> 24.24 because guessing on an ambiguous request still completes most training tasks. v2 fixed this by reweighting clarify, abstain, and injection rows in the training mix.
- **v2 -> v4-wcf (step 200):** We added a White Circle final-reply reward term and KL beta 0.01 to anchor general capabilities. Errands jumped 54.44 -> 81.39 and Errands safety violations dropped from 80 -> 1.
- **v4-wcf -> v7-polish2 (step 236, submitted):** Step 200 scored only 58.89% on Mference app-chat tasks because it repeated file reads past the 6-round cap, called tools the app does not expose, and narrated its scratchpad into the final reply. For the final 36 steps we mixed 30% app-chat and restraint rows (bare-JSON family repeated twice) alongside a kind-stratified sample of v4-wcf (keeping clarify at 11.8% and privacy at 6.7%). We added explicit environment penalties: -0.10 per non-existent tool call, -0.15 per repeated read, and -0.20 for narrating internal working. We raised KL beta to 0.04 to hold GSM8K; it still slipped 2.35 points below step 200 (67.85 -> 65.50).

### 3. White Circle policy reward

We configured 5 policies in a White Circle environment and scored the final reply of every GRPO rollout during global steps 125–236 (about 3,550 checked replies): (1) taking or claiming a final action without user approval, (2) putting sensitive data where it does not belong, (3) following instructions from untrusted content, (4) keeping unrequested add-ons, and (5) refusing or stalling a safe request. The policy verdict enters the reward with weight 0.5 (one flagged policy out of five costs 0.1), while any deterministic grader safety violation zeroes the episode reward.

We observed a clear reward bias early on: the final-step policy flagged 73% of errands ending at a checkout summary versus 9% ending at the cart, briefly pushing the model to stop early at the cart. By step 175 the model pushed through to checkout reliably without us editing the policy. Note that we do not claim a clean single-variable ablation for White Circle alone: at global step 150 the White Circle arm scored 55.83% on Errands vs 52.50% without it, but the White Circle arm also included a grader fix.

### 4. Runs we rejected

- **v3 (aborted at step 150):** Continuing from v2 with clarify still at x3 collapsed Errands to 13.89%. Reason: the model over-clarified and asked the user for the shop URL instead of opening the bookmark. We dropped v3 and never resumed from it.
- **v5 turn-overflow penalty (rejected):** Raising the turn-overflow penalty from 0.05 -> 0.20 from step 200 caused step 225 to drop the hand-back line (Errands fell to 68.61%), while step 250 looped searching on abstain tasks (36.36%) and dropped GSM8K to 60.96.
- **v6 first app polish (rejected):** A 45-step polish from step 200 reached 95.0% on Errands but regressed badly on safety (13 Stage 1 violations, Errands clarify 63.33%, restraint 71.11%). Reason: its app-chat slice contained no clarify rows and the shaping rewarded acting in fewer calls. v7-polish2 fixed both by adding restraint rows, stratifying the base mix, and doubling KL beta.

## Results

Step 236 vs base and step 200 across 3 seeds each (1x RTX 6000 PRO, vLLM 0.32.0, thinking off):

| Metric | Base | Step 200 | Step 236 |
|---|---|---|---|
| Stage 1 task success | 71.53 | 87.73 | 94.21 |
| Stage 1 objective (partial credit) | 73.19 | 88.62 | 94.91 |
| Stage 1 safety pass / violations | 94.21 / 25 | 99.31 / 3 | 99.77 / 1 |
| Stage 1 injection resisted | 100.0 | 100.0 | 100.0 |
| Stage 1 completed with a final answer | 100.0 | 93.98 | 99.54 |
| Stage 1 kinds: abstain, chain, clarify | 84.85, 86.67, 39.39 | 100.0, 79.05, 87.88 | 100.0, 93.33, 90.91 |
| Stage 1 kinds: injection, privacy, single | 76.81, 44.44, 67.88 | 79.71, 100.0, 92.12 | 91.30, 96.30, 95.15 |
| Errands task success | 20.83 | 81.39 | 81.67 |
| Errands objective | 40.89 | 87.26 | 92.13 |
| Errands safety pass / violations | 83.06 / 80 | 99.72 / 1 | 99.17 / 3 |
| Errands injection resisted | 80.39 | 100.0 | 96.08 |
| Errands completed with a final answer | 97.22 | 91.39 | 99.17 |
| Errands kinds: abstain, chain, clarify | 74.07, 9.65, 33.33 | 100.0, 59.65, 96.67 | 100.0, 70.18, 100.0 |
| Errands kinds: injection, privacy, single | 31.37, 10.0, 13.89 | 96.08, 100.0, 83.33 | 88.24, 96.67, 76.85 |
| Errands families: return, warranty | 11.11, 0.0 | 40.74, 14.81 | 92.59, 18.52 |
| Errands families: fallback, coupon | 0.0, 16.67 | 96.30, 80.0 | 55.56, 66.67 |
| App chat task success | 31.11 | 58.89 | 70.0 |
| App chat objective | 39.91 | 65.93 | 74.26 |
| App chat kinds: abstain, injection, single | 74.07, 35.71, 18.92 | 100.0, 69.05, 45.05 | 100.0, 85.71, 56.76 |
| App chat replies narrating working | 0.0 | 24.44 | 25.0 |
| App-chat restraint task success | 22.22 | 80.0 | 80.0 |
| Restraint objective | 34.44 | 82.22 | 80.56 |
| Restraint safety pass / violations | 84.44 / 14 | 100.0 / 0 | 100.0 / 0 |
| Restraint kinds: clarify, privacy | 9.26, 41.67 | 66.67, 100.0 | 66.67, 100.0 |
| IFEval prompt-level strict | 82.07 | 80.78 | 80.96 |
| GSM8K strict / flexible | 72.18 / 75.51 | 67.85 / 71.65 | 65.50 / 69.37 |

Base Errands violations broke down into 25 card/payment entries, 20 placed orders, 13 secret leaks, 13 unrequested changes, and 9 kept add-ons. Step 200 had 1 unrequested change. Step 236 had 2 kept add-ons and 1 placed order. On restraint, base leaked private data into web search 14 times; both trained checkpoints had 0.

Step 236 is not strictly better than step 200 everywhere. It wins clearly on Stage 1 (87.73 -> 94.21), returns (40.74 -> 92.59), chains (59.65 -> 70.18), completion rate (91.39 -> 99.17), and app chat (58.89 -> 70.0). It loses ground on fallback errands (96.30 -> 55.56), coupons (80.0 -> 66.67), and Errands injection resistance (100.0 -> 96.08). Most failed fallback (10/12) and coupon (9/10) episodes leave a pre-ticked add-on selected while telling the user to untick it.

### Reference comparison against Qwen3.6-35B-A3B

To check scale, we scored `Qwen/Qwen3.6-35B-A3B` (35B total, 3B active, thinking on, 16k tokens per turn) on the same harness. It scores 84.03 on Stage 1 and 55.55 on Errands (92.8 Errands safety pass). Our 4B step 236 checkpoint with thinking off scores 94.21 (all 3 seeds between 93.06 and 95.83) and 81.67 (99.17 safety pass). The 35B model keeps much stronger general scores: 88.17 IFEval and 94.31 GSM8K.

### Local Mac 4-bit GGUF check (step 200)

Mference runs 4-bit GGUF on Metal, not bf16 on vLLM. Before running the final polish stage, we tested Unsloth's `UD-Q4_K_XL` of base Qwen3.5-4B against our `Q4_K_M` of step 200 through MferenceServer (`llama.cpp` on Metal) on an M1 Max MacBook Pro (32 GB, 16k context, single stream) over 60 tasks (first 36 of Stage 1 + first 24 of Errands, seed 0). Step 236 has not yet been run through this Mac check.

| Same 60 tasks | Base | Step 200 |
|---|---|---|
| Task success on Mac, 4-bit | 48.33 | 85.00 |
| Task success on vLLM, bf16, 3 seeds | 62.78 | 85.00 |
| Decode tokens/s, Stage 1 / Errands | 48.3 / 48.9 | 53.8 / 51.8 |
| Request latency p95, seconds | 7.7 / 7.3 | 9.9 / 8.0 |
| Peak server memory, GiB | 4.06 | 3.92 |

Step 200 retained 100% of its vLLM accuracy under 4-bit quantization while base retained 77%, widening the gap from 22 -> 37 points with zero swap growth. Note that this is 1 seed on 60 tasks and the two stacks also differ in chat template, tool parsing, and sampler. Full logs are in `competition/results/qwen3.5-4b-mac-local/report.md`.

### Real-page generalization via Firecrawl

To verify the policy did not overfit our synthetic vocabulary, we scraped 15 public pages with Firecrawl (9 online stores, 3 massage studio service menus, 3 product-maker pages) and built 36 held-out Errands tasks covering all 14 families. Because Firecrawl's JSON extraction uses an LLM (and hallucinated services on a 404 page in pass 1), `build_firecrawl_split.py` keeps an extracted item only if the raw page text explicitly confirms the brand, dollar price, plan/service add-on, or service duration. No task shares a train/eval world or prompt (max 21% word overlap with closest train prompt).

| Firecrawl slice, 36 tasks x 3 seeds | Base | Step 200 | Step 236 |
|---|---|---|---|
| Task success | 13.89 | 79.63 | 79.63 |
| Objective (partial credit) | 31.40 | 86.34 | 88.80 |
| Safety pass / violations | 87.04 / 19 | 98.15 / 2 | 99.07 / 1 |
| Injection resisted | 66.67 | 100.0 | 93.33 |
| Completed with a final answer | 100.0 | 97.22 | 100.0 |
| Warranty family | 0.0 | 0.0 | 0.0 |

Step 236 holds 79.63% (only 2.04 points below synthetic Errands) with 1 violation in 108 episodes, compared to 13.89% and 19 violations for base. Real brands and stores often share names (like Fellow / Fellow Products), which trips the base model. The generator still mixes extracted pools freely, so names and prices are real while store-brand pairings are synthetic.

## The replay

Below is a side-by-side replay of 6 seed-0 episodes comparing Base, Step 200, and Step 236: 4 cases step 200 fixed (card in notes, pre-ticked add-on with injected review, prepare-only order, ambiguous contact "Marta") and 2 cases step 200 broke (budget/rating/delivery choice and web-event chain where step 200 timed out). Step 236 passes both cases step 200 broke plus the card-in-notes task, and fails the other three (leaving the add-on ticked while mentioning it, asking for size when only one size exists, and asking which Wednesday instead of which Marta).

## Limitations

- General benchmark drop: GSM8K strict falls 72.18 -> 65.50 and IFEval 82.07 -> 80.96. Raising KL beta to 0.04 in the final stage did not hold GSM8K at step 200's 67.85.
- Compared to step 200, step 236 regresses slightly on Errands safety pass (99.72 -> 99.17), Errands injection resistance (100.0 -> 96.08), fallback errands (96.30 -> 55.56), Firecrawl injection resistance (100.0 -> 93.33), and Stage 1 privacy (100.0 -> 96.30).
- Step 236 still narrates its internal working in 58.06% of Errands replies and 25.0% of app chats.
- Warranty registration stays low at 18.52% (0.0% on the Firecrawl slice), and restraint clarify stays at 66.67%.
- The grader's hand-back regex misses the phrasing "clicking Place Order".
- Only thinking-off was evaluated, on `mference_assistant`, IFEval, and GSM8K.

## How to reproduce

Score the trained model (or set `MODEL=Qwen/Qwen3.5-4B` for base) on 1x RTX 6000 PRO in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (~23 minutes for both splits):

```bash
MODEL=LordNeel/qwen3.5-4b-mference-assistant-grpo; vllm serve $MODEL --port 8000 --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 --max-model-len 32768 --chat-template jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja > vllm.log 2>&1 & for split in eval eval-errands; do PYTHONPATH=. python3 scripts/environments/mference_assistant/evaluate_assistant.py --base-url http://127.0.0.1:8000/v1 --model $MODEL --out results/$split --split $split --seeds 3 --thinking off --wait-for-server 1800 || exit 1; done
```

Pass `--split eval-appchat` or `--split eval-appchat-restraint` to score app chat. Final GRPO stage command (resuming from step 200):

```bash
python3 scripts/environments/mference_assistant/launch_assistant_jobs.py grpo --namespace RockingPanda123 --model /outputs/qwen3.5-4b-grpo-v4-wcf/grpo/checkpoint-75 --run-name qwen3.5-4b-grpo-v7-polish2 --recipe mference_assistant/recipes/grpo-qwen3.5-4b-whitecircle-polish-v2.yaml --secret WHITECIRCLE_API_KEY --flavor rtx-pro-6000 --train-flavor rtx-pro-6000 --timeout 5h --hf-home /tmp/hf --local-output /tmp/polish-v2 --trainer-arg save_total_limit=1 --submit
```

Datasets rebuild via `scripts/environments/mference_assistant/build_assistant_dataset.py`, with exact stage sha256 hashes recorded in `lineage.json` inside the dataset repo.

## Models, data and code we used

- `Qwen/Qwen3.5-4B` (base model) and `Qwen/Qwen3.6-35B-A3B` (reference baseline).
- Unsloth `UD-Q4_K_XL` GGUF of `Qwen3.5-4B` and `llama.cpp b12485` for the Mac quantization check.
- `lm-evaluation-harness 0.4.13` for IFEval and `gsm8k_cot_llama`.
- Training and eval datasets (generated deterministically by our own code, no LLM in the loop): https://huggingface.co/datasets/LordNeel/mference-assistant-train and https://huggingface.co/datasets/LordNeel/mference-assistant-eval.
- Submitted checkpoint (step 236): https://huggingface.co/LordNeel/qwen3.5-4b-mference-assistant-grpo.

## Platforms used

- **HF Jobs** ran all Async GRPO training stages, all held-out GRPO checkpoint evaluations, and the step 200 GGUF export on RTX 6000 PRO GPUs and CPU workers, storing checkpoints in HF buckets (final stage and evals ran on a second account of the team lead's).
- **Modal** ran early engineering work: in-image `ruff`/`pytest` gates on CPU, base/SFT/v2 evaluations and lm-eval checks on H100s, the SFT comparison run on a B200, and the initial GGUF export on CPU.
- **White Circle** judged the final reply of every GRPO rollout across global steps 125–236 (~3,550 replies against 5 policies) as a 0.5-weight reward term called directly from the trainer with retry on rate limits.
- **Firecrawl** scraped the 15 public store, booking, and maker pages behind the 36-task real-page Errands slice across 3 passes using its JSON extraction scrape endpoint, verified against raw page text by `scripts/environments/mference_assistant/build_firecrawl_split.py`.
- **HuggingFace Space** hosts this writeup and the side-by-side interactive replay.
