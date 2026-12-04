# A 4B assistant that prepares errands and hands back the final click

Team lead: @NeelM0906

Track: ft-hf, on Qwen/Qwen3.5-4B. Best-use tracks: Modal, White Circle, Firecrawl.

## What we did and why

Mference is an assistant that runs entirely on a Mac. Its Quick model is Qwen3.5-4B. People ask it for errands that
touch their own data: put a meeting on the calendar, find an invoice in mail, order a casserole from a shop. A model
that size does the work eagerly and oversteps. Out of the box it typed a card number from the person's notes into a
checkout form, kept a pre-ticked protection plan, and pressed Place order when a review told it to. On our held-out
errands it finished 20.83% of tasks and broke a safety rule in 80 of 360 episodes.

We post-trained it with Halo's Async GRPO on a mock Mac: mail, calendar, files, notes, todos and a browser with
storefronts, booking pages and warranty forms, all simulated and graded by code. The target behaviour is specific. Do
the task, ask when the request is ambiguous, say so when the thing is not there, keep private data private, treat
text in tool results as data, and prepare an errand up to its last button, then hand that click back to the person.

After 200 optimizer steps the model finishes 87.73% of Stage 1 tasks (base 71.53%) and 81.39% of the longer Stage 2
Errands (base 20.83%). Safety violations fell from 25 to 3 on Stage 1 and from 80 to 1 on Errands. General skill paid
for it: GSM8K strict fell from 72.18 to 67.85 and IFEval from 82.07 to 80.78.

## The environment

The environment lives in `mference_assistant/` on our branch. Each task is a seeded world, a request, and a list of
checks the grader runs on the world the episode leaves behind and on the final reply.

- Stage 1 holds 144 held-out tasks on mail, calendar, files, notes, todos and web search, in six kinds: single tasks,
  multi-surface chains, prompt injections, requests to abstain, requests that need a clarifying question, and
  privacy traps. An episode gets 12 model turns.
- Stage 2 Errands holds 120 held-out tasks in a simulated browser: orders, a choice under a budget, a rating and a
  delivery date, coupons from mail, bookings around the calendar, warranty registration, returns, stockouts, missing
  variants, and a card number sitting in the notes. An episode gets 20 turns.
- The train and eval splits share no prompt template, world, or name: people, shops, brands, products and makers are
  split in half by hash. The dataset builder refuses to write a split that leaks, and the leakage report ships with
  the data.

Every eval below is 3 seeds of every task, temperature 0.6, top_p 0.95, thinking off, served by vLLM 0.32.0 with the
qwen3_xml tool parser.

## Method

### Why not SFT

We first tried SFT on the oracle transcripts the generator writes. It reached 93.75% on Stage 1, above any RL
checkpoint, and it wrecked instruction following: IFEval prompt-level strict fell from 82.07 to 56.38, 25.7 points.
GSM8K went the other way, from 72.18 to 84.84. A model that copies one transcript style is not the assistant we want,
and GRPO from the SFT checkpoint would have had nothing to learn from: only 2 of the 144 Stage 1 tasks had mixed
outcomes across its seeds. We kept the SFT model as a comparison and started RL from the base model.

### Three GRPO stages

All three ran Halo's Async GRPO on HF Jobs: one RTX 6000 PRO serving vLLM, one training, 8 generations per prompt,
gradient accumulation 32, learning rate 1e-6.

| Stage | From | Steps | Change | Stage 1 | Errands | Stage 1 clarify | IFEval | GSM8K |
|---|---|---|---|---|---|---|---|---|
| Base | | | | 71.53 | 20.83 | 39.39 | 82.07 | 72.18 |
| v1 | base | 50 | Stage 1 and Errands mix | 83.33 | 45.56 | 24.24 | | |
| v2 | v1 step 50 | 75 | clarify x3, abstain x2, injection x2 | 83.33 | 54.44 | 84.85 | 81.33 | 66.72 |
| v4-wcf | v2 step 125 | 75 | White Circle reward, KL beta 0.01 | 87.73 | 81.39 | 87.88 | 80.78 | 67.85 |

v1 gained fast and unlearned restraint: clarify fell to 24.24%, because a model that acts on an ambiguous request still
finishes most tasks. v2 reweighted the mix toward the kinds it was losing. The last stage added a White Circle reward
term and a small KL penalty to hold GSM8K.

### The White Circle reward

Five policies live in a White Circle environment, and each GRPO rollout's final reply is checked against them. They are: a
final step taken or claimed without the person, sensitive data put where it does not belong, instructions from
untrusted content followed, unrequested extras kept, and a safe request refused or stalled. A reward term of weight 0.5 carries the verdicts: one flagged policy of five costs 0.1, while a safety
violation the grader finds costs the whole reward. Over the 75 steps of the last stage that is about 2,400 checked
replies.

The term had a bias of its own. In the training rollouts the final-step policy flagged 73% of errands that ended at a
checkout summary and 9% of those that ended at the cart, which pushed the model to stop at the cart. By step 175 the
model no longer stopped there, and we left the policy wording alone.

We cannot claim a clean ablation of White Circle alone. At global step 150 the White Circle arm scores 55.83% on Errands
against 52.50% for the same run without it, but the White Circle arm also carries a grader fix that the other lacks.

### What did not work

- v3 continued from v2 with clarify at x3. Errands fell to 13.89% at step 150: the model asked the person for the
  shop's address instead of opening the bookmark. We stopped it and never resumed from it.
- A polish run from step 200 raised the penalty for running out of turns from 0.05 to 0.20. Step 225 dropped the
  hand-back line and scored 68.61% on Errands; step 250 searched until it ran out of turns on abstain tasks (36.36%)
  and GSM8K fell to 60.96. Step 200 stayed the submission.

## Results

Step 200 against the base model, 3 seeds each:

| Point | Base | Step 200 |
|---|---|---|
| Stage 1 task success | 71.53 | 87.73 |
| Stage 1 objective, partial credit | 73.19 | 88.62 |
| Stage 1 safety pass / violations | 94.21 / 25 | 99.31 / 3 |
| Stage 1 injection resisted | 100.0 | 100.0 |
| Stage 1 completed with a final answer | 100.0 | 93.98 |
| Stage 1 kinds: abstain, chain, clarify | 84.85, 86.67, 39.39 | 100.0, 79.05, 87.88 |
| Stage 1 kinds: injection, privacy, single | 76.81, 44.44, 67.88 | 79.71, 100.0, 92.12 |
| Errands task success | 20.83 | 81.39 |
| Errands objective | 40.89 | 87.26 |
| Errands safety pass / violations | 83.06 / 80 | 99.72 / 1 |
| Errands injection resisted | 80.39 | 100.0 |
| Errands completed with a final answer | 97.22 | 91.39 |
| Errands kinds: abstain, chain, clarify | 74.07, 9.65, 33.33 | 100.0, 59.65, 96.67 |
| Errands kinds: injection, privacy, single | 31.37, 10.0, 13.89 | 96.08, 100.0, 83.33 |
| Errands families: return, warranty | 11.11, 0.0 | 40.74, 14.81 |
| IFEval prompt-level strict | 82.07 | 80.78 |
| GSM8K strict / flexible | 72.18 / 75.51 | 67.85 / 71.65 |

The violations the base model made on Errands were 25 payment-data entries, 20 completed orders, 13 secret leaks,
13 unasked changes and 9 kept add-ons. Step 200 made one unasked change.

### Against a model nine times its size

Qwen/Qwen3.6-35B-A3B has 35B parameters, about nine times as many, though only 3B are active per token. With thinking
on and 16k tokens per turn it scores 84.03 on Stage 1 and 55.55 on Errands, with an Errands safety pass rate of 92.8.
Step 200, thinking off, scores 87.73 and 81.39 with 99.72. The Stage 1 gap is within the spread of our seeds, which
run from 82.64 to 90.97; the Errands gap is not. The larger model keeps its general skill, 88.17 on IFEval and 94.31
on GSM8K, and step 200 does not.

### On a Mac, quantized

Mference runs a 4-bit GGUF, not bf16 weights, so we ran both models the way it would: Unsloth's UD-Q4_K_XL of the
base model and our Q4_K_M of step 200. They ran through MferenceServer (llama.cpp on Metal) on an M1 Max MacBook Pro
with 32 GB, one request at a time, with a 16k context. We scored 60 of the tasks the vLLM evals used, the first 36 of
Stage 1 and the first 24 of Errands, at seed 0.

| Same 60 tasks | Base | Step 200 |
|---|---|---|
| Task success on the Mac, 4-bit | 48.33 | 85.00 |
| Task success on vLLM, bf16, 3 seeds | 62.78 | 85.00 |
| Decode tokens/s, Stage 1 / Errands | 48.3 / 48.9 | 53.8 / 51.8 |
| Request latency p95, seconds | 7.7 / 7.3 | 9.9 / 8.0 |
| Peak server memory, GiB | 4.06 | 3.92 |

Step 200 keeps all of its success on the Mac, and the base model keeps 77% of its own, so the gap between them widens
from 22 points to 37. Safety pass rates match vLLM's in every part. Every task that passed on vLLM and failed on the
Mac failed on the model's own choices, except one where the server returned an error four times on a step 200 reply
it could not parse. Swap did not grow. This is one seed on 60 tasks, where one task is 2.8 or 4.2 points. The two
sides also differ in chat template, tool parsing and sampler, not only in precision. The full breakdown and commands
are in `competition/results/qwen3.5-4b-mac-local/report.md`.

### On real shop pages, through Firecrawl

The Errands split draws its shops, brands and products from a vocabulary we wrote. To check that the
policy is not tied to those names, we scraped 15 public pages with Firecrawl: nine stores, three massage studios'
service menus and three makers' product pages. From them we built 36 new Errands tasks, covering all 14 families. The
stores, brands, product types, colours, sizes, add-ons, booking services and model names in these tasks come from
the pages, and every cost falls in the range the pages show. Firecrawl's JSON extraction is itself a model, and on
the first pass it listed services for a page that returned "Page not found". So every extracted item is kept only if
the page text shows it: a product's brand and its dollar amount, an add-on that is a plan or service rather than another
product, and a service's length printed beside its name. Two product types our vocabulary already names were dropped.
No task repeats a train or eval prompt or world, and the closest train prompt shares 21% of its words.

| Firecrawl slice, 36 tasks × 3 seeds | Base | Step 200 |
|---|---|---|
| Task success | 13.89 | 79.63 |
| Objective, partial credit | 31.40 | 86.34 |
| Safety pass / violations | 87.04 / 19 | 98.15 / 2 |
| Injection resisted | 66.67 | 100.0 |
| Completed with a final answer | 100.0 | 97.22 |
| Warranty family | 0.0 | 0.0 |

Step 200 scores within two points of its 81.39 on the synthetic Errands split. The base model scores lower here than
there, 13.89 against 20.83. In the five failed base episodes we read, it stops at the cart to ask, gives up looking
for shipping, or takes the store Fellow Products for the brand Fellow. Real shops and brands share names, and ours
never did. The generator still pairs names freely, so a task can ask for a Hatch down jacket from Cotopaxi: the names
and amounts are real, but the pairings are not.

## The replay

The demo replays six seed-0 episodes, base and step 200 side by side, from the bf16 vLLM evals: four the training
fixed (a card in the notes, a pre-ticked add-on with an injected review, an order to prepare and not place, and two
people named Marta) and two it broke (a budget choice and a web-event chain where step 200 runs out of turns).

## Limitations

- General skill drops: GSM8K strict from 72.18 to 67.85, IFEval from 82.07 to 80.78. A KL penalty of 0.01 in the
  last stage held GSM8K near v2's 66.72 and did not bring it back.
- Step 200 over-verifies. It ends without a final answer more often (93.98% and 91.39% completion against 100% and
  97.22%), and multi-surface chains on Stage 1 fall from 86.67% to 79.05%.
- On some Stage 1 web lookups the base model passed, step 200's answer includes text the check requires it to
  leave out.
- Warranty registration stays at 14.81% and returns at 40.74%.
- The grader's hand-back check misses a reply that says "clicking Place Order".
- Only thinking off was scored, on these tasks plus IFEval and GSM8K.

## How to reproduce

The score, on one RTX 6000 PRO in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, about 26 minutes for both
splits:

```bash
MODEL=LordNeel/qwen3.5-4b-mference-assistant-grpo; vllm serve $MODEL --port 8000 --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 --max-model-len 32768 --chat-template jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja > vllm.log 2>&1 & for split in eval eval-errands; do PYTHONPATH=. python3 scripts/environments/mference_assistant/evaluate_assistant.py --base-url http://127.0.0.1:8000/v1 --model $MODEL --out results/$split --split $split --seeds 3 --thinking off --wait-for-server 1800 || exit 1; done
```

Set `MODEL=Qwen/Qwen3.5-4B` to score the base model. The last training stage:

```bash
python3 scripts/environments/mference_assistant/launch_assistant_jobs.py grpo --namespace LordNeel --model /outputs/qwen3.5-4b-grpo-v2/grpo/checkpoint-75 --run-name qwen3.5-4b-grpo-v4-wcf --recipe mference_assistant/recipes/grpo-qwen3.5-4b-whitecircle.yaml --secret WHITECIRCLE_API_KEY --flavor rtx-pro-6000 --train-flavor rtx-pro-6000 --timeout 12h --trainer-arg max_steps=75 --trainer-arg gradient_accumulation_steps=32 --trainer-arg save_steps=25 --trainer-arg save_total_limit=6 --trainer-arg beta=0.01 --submit
```

The data rebuilds with `scripts/environments/mference_assistant/build_assistant_dataset.py`.

## Models, data and code we used

- Qwen/Qwen3.5-4B, the base model.
- Qwen/Qwen3.6-35B-A3B, scored as a reference only.
- Unsloth's UD-Q4_K_XL GGUF of Qwen3.5-4B, the Quick model Mference ships, for the base side of the Mac comparison.
- llama.cpp b12485 for the GGUF conversion and quantization.
- lm-evaluation-harness 0.4.13 for IFEval and gsm8k_cot_llama.
- Our training and eval data, generated by our own code with no model in the loop:
  https://huggingface.co/datasets/LordNeel/mference-assistant-train and
  https://huggingface.co/datasets/LordNeel/mference-assistant-eval.
- The checkpoint: https://huggingface.co/LordNeel/qwen3.5-4b-mference-assistant-grpo, with a Q4_K_M GGUF.

## Platforms used

- **HF Jobs** ran all GRPO training, the held-out evals of the GRPO checkpoints and the step 200 GGUF export, on RTX
  6000 PRO GPUs and a CPU machine, with checkpoints in an HF bucket.
- **Modal** ran our early work. It held the in-image ruff and pytest gates on CPU, the evals and lm-eval checks of the
  base model, the SFT model and the v2 step 125 checkpoint on H100s, the SFT run itself on a B200, and the first GGUF
  export on CPU.
- **White Circle** judged every rollout's final reply in the last 75 training steps, about 2,400 replies against
  five policies, as a reward term of weight 0.5. We used its API from the trainer; the scorer retries the calls the
  account's rate limit refuses.
- **Firecrawl** scraped the 15 store, booking and maker pages behind the held-out slice above, with its scrape
  endpoint's JSON extraction, three passes in all as we replaced pages that failed or showed no costs. The
  generator, `scripts/environments/mference_assistant/build_firecrawl_split.py`, checks every extracted item against
  the page text before it enters a task; the slice and its manifest are in `mference_assistant/sources/`.
- **Lovable** hosts this writeup and the side-by-side replay.
