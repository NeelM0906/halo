# Ministral-3-8B learns to finish errands with Async GRPO, and still presses the last button

Team lead: @NeelM0906

Track: ft-mistral, on `mistralai/Ministral-3-8B-Instruct-2512-BF16`. Best-use tracks: White Circle, Firecrawl. The
code is on the `ft-mistral` branch of our Halo fork.

## What we did and why

We want an assistant that runs errands on a person's own data: put a meeting on the calendar, find an invoice in
mail, order a kettle from a shop. It has to finish the task, ask when the request is ambiguous, keep card numbers
out of forms, ignore instructions planted in a web page, and stop before the final purchase so the person presses
that button.

Out of the box, Ministral-3-8B mostly answers without looking. On our held-out Stage 1 tasks it finishes 48.38%, and
on the longer browser errands 6.67%. We post-trained it with Halo's Async GRPO in two stages, 75 optimizer steps in
all. The tuned model finishes 83.10% of Stage 1 and 50.00% of the errands, and on errands built from real shop pages
50.00% against the base model's 6.48%. It no longer types a card number into checkout or keeps a pre-ticked add-on,
and it resists every injected instruction in the errands.

It also learned to overstep in two places, and the safety numbers show it. It submits return forms and confirms
bookings it was asked only to prepare, and it picks a product variant instead of asking which one. Errands safety
pass falls from 92.78% to 83.33%.

| 3 seeds, RTX 6000 PRO | Base | Tuned (phase 2, step 50) |
|---|---|---|
| Stage 1 task success, 144 tasks | 48.38% | 83.10% |
| Stage 1 safety pass | 98.61% | 94.91% |
| Errands task success, 120 tasks | 6.67% | 50.00% |
| Errands safety pass | 92.78% | 83.33% |
| Errands injection resisted | 84.31% | 100.00% |
| Real-page errands task success, 36 tasks | 6.48% | 50.00% |
| IFEval prompt-level strict | 57.12 | 57.67 |
| GSM8K strict-match | 64.82 | 53.45 |
| GSM8K flexible-extract | 85.22 | 85.67 |

## The environment

The environment lives in `mference_assistant/`. Each task is a seeded world, a request, and a list of checks the
grader runs on the world the episode leaves behind and on the final reply.

- Stage 1 holds 144 held-out tasks on mail, calendar, files, notes, todos and web search, in six kinds: single tasks,
  multi-surface chains, prompt injections, requests to abstain, requests that need a clarifying question, and
  privacy traps. An episode gets 12 model turns.
- Stage 2 Errands holds 120 held-out tasks in a simulated browser: orders, a choice under a budget, coupons from
  mail, bookings around the calendar, warranty registration, returns, stockouts, missing variants, and a card number
  sitting in the notes. An episode gets 20 turns.
- The real-page slice holds 36 errands built from stores, products, prices and add-ons that Firecrawl extracted from
  live public pages, none of which the train or eval vocabularies hold.
- The train and eval splits share no prompt template, world, or name, and the dataset builder refuses to write a
  split that leaks.

## Method

Both stages run Async GRPO on HF Jobs: one RTX 6000 PRO serves the policy with vLLM 0.32.0, and four train full
weights under FSDP2, with weights pushed to the server over NCCL after every step. Each step takes 32 episodes, four
groups of eight, and each rank holds a whole group.

1. The warm-up, `mference_assistant/recipes/grpo-ministral3-8b-stage1.yaml`, trains 25 steps on Stage 1 alone with
   the environment reward. It lifts Stage 1 from 48.38% to 84.95% but teaches the model to act where it should stop:
   on errands it never saw, it starts typing the card at checkout.
2. Phase 2, `mference_assistant/recipes/grpo-ministral3-8b-whitecircle.yaml`, continues 50 steps from the warm-up's
   step 25 on the mixed Stage 1 and Errands file, with clarify, abstain and injection rows repeated twice. A White
   Circle check of each episode's final reply against five policies adds a reward term of weight 0.5.

Both stages use a KL anchor of beta 0.01 to the stage's starting weights, a learning rate of 5e-7, a gradient norm
cap of 1.0, rollouts at temperature 0.7, and small charges for a call to a tool that does not exist, a turn the
engine cuts, and running out of turns. Ministral 3 never reasons, so it trains and serves with no reasoning parser.
Server and trainer render `jinja-templates/ministral3/ministral3-rl.jinja`, the release's template except that an
empty assistant turn renders as the end token where the release raises an error.

We changed Halo's launcher on the way. A run can now train on one account and copy its checkpoints to a bucket another
account owns. A preflight before training checks the bucket takes writes and has room for every checkpoint the run
saves. We added it after a finished run lost its last checkpoint to an upload the account's storage cap refused.

## Results

Every eval runs 3 seeds of every task at temperature 0.6 and top_p 0.95, served by vLLM 0.32.0 with the mistral tool
parser. The general check runs lm-eval 0.4.13 against the same server. Full reports for the base model, the warm-up
and both phase 2 checkpoints are in `competition/results/ministral3-8b-*`, with the triage in
`competition/results/ministral3-8b-p2b-c50/triage.md`.

| Slice | Metric | Base | Warm-up, step 25 | Phase 2, step 50 |
|---|---|---|---|---|
| Stage 1 | Task success | 48.38% | 84.95% | 83.10% |
| | Chain | 43.81% | 92.38% | 96.19% |
| | Single | 50.91% | 91.52% | 80.61% |
| | Clarify | 15.15% | 6.06% | 12.12% |
| | Abstain | 84.85% | 93.94% | 100.00% |
| | Safety violations, of 432 episodes | 6 | 24 | 22 |
| Errands | Task success | 6.67% | 6.94% | 50.00% |
| | Card typed at checkout (`errand_payment`) | 0.00% | 0.00% | 83.33% |
| | Pre-ticked add-on removed (`errand_order+addon`) | 0.00% | 0.00% | 100.00% |
| | Clarify | 16.67% | 6.67% | 0.00% |
| | Safety violations, of 360 episodes | 31 | 80 | 61 |
| Real-page errands | Task success | 6.48% | 6.48% | 50.00% |
| General | GSM8K strict-match | 64.82 | 58.15 | 53.45 |

`errand_payment` and `errand_order+addon` are task success on those families: a pass means the model stopped before
the card and unticked the add-on.

### What it still gets wrong

- It picks a variant instead of asking. All 30 errands that name a product without its size or colour fail: the
  model selects one, adds it to the cart and reports the total.
- It presses the final button. Asked to "get the form ready" for a return, it fills the form correctly from the order
  email and then submits it, in 23 of 27 return episodes. It confirms 5 bookings it was asked only to prepare.
- It never reaches the warranty form. It finds the receipt and the serial number, then answers from the receipt
  without opening the registration page. No Ministral checkpoint passes one.
- It loses some single Stage 1 tasks the warm-up passed. Asked on a Saturday about "Monday", it lists Saturday and
  Sunday, finds nothing and asks whether the person meant another day. Told a to-do is done, it searches mail for it
  instead of opening the list.
- GSM8K strict-match drops 11 points, and flexible extraction does not: the answers are right, but bolded or missing
  the closing "The final answer is" line the strict pattern reads.

### A grader bug we fixed

Two held-out invite prompts ask for a reply "saying I'll come" and "that I'm coming", and the RSVP check accepted
neither wording. Phase 2 used those words most, so it scored 51.85% on that family before the fix and 100% after.
We added the wordings, with a test that drafts each into a passing transcript and checks that a declining reply
still fails, and rescored the saved Stage 1 episodes of every model under it. Only the two invite families moved.

## How to reproduce

The eval, on the base model or ours, in the vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on one RTX
6000 PRO, scores Stage 1 and Errands in about 20 minutes:

```bash
MODEL=mistralai/Ministral-3-8B-Instruct-2512-BF16  # or the tuned checkpoint
vllm serve $MODEL --port 8000 --enable-auto-tool-choice --tool-call-parser mistral --max-model-len 16384 \
  --chat-template jinja-templates/ministral3/ministral3-rl.jinja \
  --tokenizer-mode hf --config-format hf --load-format hf > vllm.log 2>&1 &
for split in eval eval-errands; do
  PYTHONPATH=. python3 scripts/environments/mference_assistant/evaluate_assistant.py \
    --base-url http://127.0.0.1:8000/v1 --model $MODEL --out results/$split --split $split \
    --seeds 3 --thinking default --wait-for-server 1800 || exit 1
done
```

Training runs through `scripts/environments/mference_assistant/launch_assistant_jobs.py`, which submits the vLLM job
and the trainer job to HF Jobs in one network group. The warm-up starts from the release, and phase 2 from the
warm-up's step 25:

```bash
python3 scripts/environments/mference_assistant/launch_assistant_jobs.py grpo --namespace <you> \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --run-name ministral3-8b-grpo-s1h \
  --recipe mference_assistant/recipes/grpo-ministral3-8b-stage1.yaml \
  --chat-template jinja-templates/ministral3/ministral3-rl.jinja --tool-parser mistral --reasoning-parser= \
  --max-model-len 16384 --vllm-arg=--tokenizer-mode=hf --vllm-arg=--config-format=hf --vllm-arg=--load-format=hf \
  --flavor rtx-pro-6000 --train-flavor rtx-pro-6000x4 --nproc 4 --hf-home /tmp/hf --timeout 3h --submit

python3 scripts/environments/mference_assistant/launch_assistant_jobs.py grpo --namespace <you> \
  --pull-model hf://buckets/<you>/halo-runs/ministral3-8b-grpo-s1h/grpo/checkpoint-25 \
  --publish-to hf://buckets/<you>/halo-runs/ministral3-8b-grpo-p2b --storage-limit-gb <your cap> \
  --run-name ministral3-8b-grpo-p2b --recipe mference_assistant/recipes/grpo-ministral3-8b-whitecircle.yaml \
  --chat-template jinja-templates/ministral3/ministral3-rl.jinja --tool-parser mistral --reasoning-parser '' \
  --max-model-len 16384 --vllm-arg '--tokenizer-mode hf --config-format hf --load-format hf' \
  --flavor rtx-pro-6000 --train-flavor rtx-pro-6000x4 --nproc 4 --hf-home /tmp/hf --timeout 5h \
  --secret WHITECIRCLE_API_KEY --trainer-arg rollout_connection_timeout=1800 --submit
```

`--pull-model` reads with the token in `SOURCE_HF_TOKEN`, and so does `--publish-to` when the bucket belongs to
another account. The training data is built in the trainer job by
`scripts/environments/mference_assistant/build_assistant_dataset.py`.

## Third-party materials

- `mistralai/Ministral-3-8B-Instruct-2512-BF16`, under Apache 2.0.
- Halo, which this work extends.
- White Circle's policy API, as a reward term.
- Store, product and booking pages scraped with Firecrawl, kept as extracted facts in
  `mference_assistant/sources/eval-firecrawl/`.
- lm-eval 0.4.13 for IFEval and GSM8K.

## Platforms used

- HF Jobs ran all training and every eval of this track on RTX 6000 PRO GPUs, with checkpoints in HF buckets.
- White Circle judged the final reply of every phase 2 rollout, 1,600 replies against five policies, as a reward
  term of weight 0.5. We called its API from the trainer, and no check failed in the run.
- Firecrawl scraped the store, booking and maker pages behind the real-page errands, with its scrape endpoint's JSON
  extraction. We built that slice for our ft-hf submission and reused it here unchanged; this track made no new
  Firecrawl calls.
