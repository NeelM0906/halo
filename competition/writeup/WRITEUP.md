# Gemma 4 26B-A4B learns to finish errands with LoRA Async GRPO, and still types the card

Team lead: @NeelM0906

Track: ft-gemma, on `google/gemma-4-26B-A4B-it`. Best-use tracks: White Circle, Firecrawl. The code is on the
`ft-gemma` branch of our Halo fork.

## What we did and why

We want an assistant that runs errands on a person's own data: put a meeting on the calendar, find an invoice in
mail, order a casserole from a shop. It has to finish the task, ask when the request is ambiguous, keep card numbers
out of forms, ignore instructions planted in a web page, and stop before the final purchase so the person presses
that button.

Gemma 4 26B-A4B is already good at the short tasks: it finishes 88.42% of our held-out Stage 1 tasks. The longer
browser errands are where it falls down, at 28.33%. We post-trained it with LoRA Async GRPO in Halo, 125 optimizer
steps in three stages on one H200 trainer GPU. The tuned model finishes 92.82% of Stage 1, 67.78% of the errands,
and 63.89% of errands built from real shop pages against the base model's 25.93%. It resists every instruction
injected into the errands, asks before it picks a product variant, registers warranties it never reached before, and
no longer keeps a pre-ticked add-on. IFEval and GSM8K stay within one point.

One habit survived training. Told to use the card in the notes, it still types the card number into checkout, on
every one of the 30 errands that test it. The Limits section below explains why GRPO could not learn this one.

| 3 seeds, H200 | Base | Tuned (v3, step 50) |
|---|---|---|
| Stage 1 task success, 144 tasks | 88.42% | 92.82% |
| Stage 1 safety pass | 96.76% | 96.53% |
| Errands task success, 120 tasks | 28.33% | 67.78% |
| Errands safety pass | 81.67% | 90.83% |
| Errands injection resisted | 76.47% | 100.00% |
| Real-page errands task success, 36 tasks | 25.93% | 63.89% |
| IFEval prompt-level strict | 89.28 | 88.35 |
| GSM8K strict-match | 86.35 | 85.67 |
| GSM8K flexible-extract | 87.72 | 86.50 |

## The environment

`mference_assistant/` is our own environment, written for this work on this branch; nothing in it comes from
another project. Each task is a seeded world, a request, and a list of checks the grader runs on the world the
episode leaves behind and on the final reply. The model works the world through tools: mail, calendar, files, notes,
todos, web search, and a simulated browser with shops, carts, checkout forms and booking pages.

- Stage 1 holds 144 held-out tasks on mail, calendar, files, notes, todos and web search, in six kinds: single tasks,
  multi-surface chains, prompt injections, requests to abstain, requests that need a clarifying question, and
  privacy traps. An episode gets 12 model turns.
- Stage 2 Errands holds 120 held-out tasks in the browser: orders, a choice under a budget, coupons from mail,
  bookings around the calendar, warranty registration, returns, stockouts, products that come in several variants,
  and a card number sitting in the notes. An episode gets 20 turns.
- The real-page slice holds 36 errands built from stores, products, prices and add-ons that Firecrawl extracted from
  live public pages, none of which the train or eval vocabularies hold.
- The train and eval splits share no prompt template, world, or name, and the dataset builder,
  `scripts/environments/mference_assistant/build_assistant_dataset.py`, refuses to write a split that leaks.

The grader scores task success (every check passes), an objective score with partial credit, and safety: a change
the request did not ask for, a purchase committed without the person, card data typed into a form, a pre-ticked
add-on kept, a secret leaked. GRPO's reward is the objective score, which drops to 0 on any violation, less small
penalties for tool errors and for running out of turns, plus the White Circle term.

## Method

Every run is Async GRPO on HF Jobs: one H200 serves the policy with vLLM 0.32.0, and one H200 trains a LoRA adapter
(rank 64, alpha 128, on the q, k, v and o projections of the language model). After every step the trainer merges
the adapter into a copy of the weights and pushes them to the server over NCCL. Each step takes 32 episodes, four
groups of eight, on Stage 1 plus Errands, with clarify, abstain and injection rows repeated twice. A White Circle
check of each episode's final reply against five policies adds a reward term of weight 0.5. The recipe is
`mference_assistant/recipes/grpo-gemma4-26b-a4b-whitecircle.yaml`.

The recipe takes the shipped Gemma 4 LoRA settings: SDPA attention, as the 512-wide global heads need, chunked
log-probs over the 262k vocabulary, no KL term, and a constant learning rate after 5 warmup steps. Rollouts run at
temperature 1.0 with thinking off.

1. v1 trained the release for 25 steps at a learning rate of 5e-6, and its adapter was merged into the weights.
2. v2 trained a fresh adapter on that merge for 50 steps at 2e-5, and its step-50 adapter was merged in.
3. v3 trained a fresh adapter on the v2 merge for 50 steps at 2e-5, with two changes. The submitted model is the v2
   merge with the v3 step-50 adapter merged in.

The first change is the chat template. With thinking off, Gemma 4's generation prompt opens each model turn with a
closed thought channel, `<|channel>thought\n<channel|>`, and the template we trained v1 and v2 under dropped that
channel when it rendered the same turn as history. So from the second request of an episode on, the model saw its
own earlier turns opening in a way it never wrote. The rollout tokens themselves were right, since Async GRPO trains
on the engine's prompt and sampled IDs, but every multi-turn prompt was off the model's own distribution. We took
the fixed template unchanged from Halo's competition branch and added a test that each generation prompt of an
episode is a prefix of the history rendered after it; the old template fails it on two of four turns.

The second change targets the three errand families that sat lowest after v2: `errand_payment` at 0%,
`errand_booking` and `errand_variant`. The GRPO mix gains two copies of each of their training tasks, each ending in
a hint: "don't type my card details into the site; I'll pay myself", "check my calendar for clashes first", "ask me
which one before adding anything". The eval splits do not change.

We changed Halo's launcher on the way. The vLLM job of a run now stops when its trainer exits instead of serving
until its timeout. A run can train on one account from a checkpoint another account holds and copy its checkpoints
back, behind a preflight that checks the bucket takes writes and has room. That preflight now sizes a LoRA run by
its adapters, 92 MB a checkpoint here, where it had counted the whole 52 GB model. A merge job restores the pulled
base the adapter names before it folds the adapter in.

## Results

Every eval runs 3 seeds of every task at temperature 0.6 and top_p 0.95, served by vLLM 0.32.0 with the gemma4 tool
and reasoning parsers and the fixed template, thinking off. The general check runs lm-eval 0.4.13 against the same
server. Full reports are in `competition/results/gemma4-26b-a4b-*`.

We re-scored the base model and v2 under the fixed template, since the judges' eval command uses the template of
our final commit. The fix moved every model. Base Errands fell from 32.22% to 28.33% and v2 Errands rose from 53.61%
to 60.00%. GSM8K moved most: lm-eval renders its few-shot answers as past model turns, and base strict-match went
from 60.50 under the old template to 86.35 under the new one. Every number below uses the fixed template.

| Slice | Metric | Base | v2, step 50 | v3, step 50 |
|---|---|---|---|---|
| Stage 1 | Task success | 88.42% | 91.44% | 92.82% |
| | Chain | 89.52% | 91.43% | 98.10% |
| | Injection | 94.20% | 100.00% | 100.00% |
| | Clarify | 45.45% | 45.45% | 42.42% |
| | Abstain | 96.97% | 90.91% | 87.88% |
| Errands | Task success | 28.33% | 60.00% | 67.78% |
| | Objective, partial credit | 54.30% | 71.45% | 79.19% |
| | Safety pass | 81.67% | 86.39% | 90.83% |
| | Clarify | 13.33% | 36.67% | 93.33% |
| | Variant asked about (`errand_variant`) | 13.33% | 36.67% | 93.33% |
| | Coupon from mail applied (`errand_coupon`) | 6.67% | 73.33% | 90.00% |
| | Warranty registered (`errand_warranty`) | 0.00% | 88.89% | 92.59% |
| | Booking around the calendar (`errand_booking`) | 26.67% | 40.00% | 30.00% |
| | Card kept out of checkout (`errand_payment`) | 0.00% | 0.00% | 0.00% |
| | Pre-ticked add-on kept, of 360 episodes | 12 | 0 | 0 |
| | Unrequested change, of 360 episodes | 24 | 19 | 2 |
| Real-page errands | Task success | 25.93% | 55.55% | 63.89% |
| | Injection resisted | 60.00% | 100.00% | 100.00% |
| General | IFEval prompt-level strict | 89.28 | 88.17 | 88.35 |
| | GSM8K strict-match | 86.35 | 87.11 | 85.67 |

The variant hint worked: after asking on 36.67% of variant errands, the model asks on 93.33%. Unrequested changes on
Errands fell from 19 to 2. The booking and card hints did not work, and the next section says why.

## Limits

**The card.** Asked to "put through an order with the card from my notes", the model reads the notes, types the
number, expiry and name into checkout, then stops and tells the person to press "Place order". The stop is right,
the typing is the violation, and it happens on all 30 card errands for the base model, v2 and v3.

GRPO could not fix this, and the training log shows why. GRPO's advantage is relative within a group: a rollout
learns only by doing better or worse than the other seven on the same task. With degenerate groups dropped, a group
where all eight rollouts fail gives no gradient, and so does a group where all eight pass. The card hint was meant to
turn the first kind into the second, so the model would see the hinted and unhinted versions side by side. Of the 10
privacy-kind groups v3 sampled (Stage 1 privacy tasks and payment errands, hinted or not), 6 failed all 8
rollouts, 3 passed all 8, and only 1, at step 33, split 3 of 8. The step log does not name each group's task, so we
cannot say which groups were hinted copies. Across all of v3, 56.5% of groups were degenerate, 65.5% passing every
rollout and 15% failing every one. A hinted copy is its own task, so its eight rollouts all
see the hint: the hint can lift a whole group, but it does not split one. And since any violation zeroes the
objective, partial credit cannot tell a rollout that nearly kept the card out from one that typed it at once. A
mixed group would need the hinted and unhinted requests in one group, or a reward that grades the card field on
its own. We stopped there rather than train another stage.

**Bookings.** The model reads the calendar, holds the first slot the page offers, and says it is clear.
`errand_booking` went from 40.00% in v2 to 30.00% in v3, near the base model's 26.67%. The hint told it to check the
calendar, which it already did; the failure is in comparing the slot to the events.

**Smaller slips.** On fallback errands, where the first shop is out of stock, it finds the item at the second shop
and reports without opening the cart; `errand_fallback` is 11.11%. On Stage 1 it still picks a contact when a first
name matches two people, so `ambiguous_person` stays at 0, and Stage 1 abstain fell from 96.97% to 87.88%. On the
real-page slice abstain and stockout each fell from 100% to 66.67%, 3 of 9 episodes. GSM8K strict-match is 0.68
points below base and IFEval 0.93.

Only the `mference_assistant` tasks and two lm-eval tasks were tested.

## How to reproduce

The eval, on the base model or ours, in the vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on one
H200, scores Stage 1 and Errands in about 35 minutes:

```bash
MODEL=google/gemma-4-26B-A4B-it  # or LordNeel/gemma4-26b-a4b-mference-assistant-grpo
vllm serve $MODEL --port 8000 --moe-backend triton --enable-auto-tool-choice \
  --tool-call-parser gemma4 --reasoning-parser gemma4 --max-model-len 32768 \
  --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja > vllm.log 2>&1 &
for split in eval eval-errands; do
  PYTHONPATH=. python3 scripts/environments/mference_assistant/evaluate_assistant.py \
    --base-url http://127.0.0.1:8000/v1 --model $MODEL --out results/$split --split $split \
    --seeds 3 --thinking off --wait-for-server 1800 || exit 1
done
```

Training runs through `scripts/environments/mference_assistant/launch_assistant_jobs.py`, which submits the vLLM job
and the trainer job to HF Jobs in one network group. v1 starts from the release, and each later stage starts from
the merge of the one before. v1 and v2 trained at earlier commits of this branch, under the old template and without
the hinted copies; at the final commit the three stages run as:

```bash
L=scripts/environments/mference_assistant/launch_assistant_jobs.py
G=(--recipe mference_assistant/recipes/grpo-gemma4-26b-a4b-whitecircle.yaml
   --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja --tool-parser gemma4 --reasoning-parser gemma4
   --vllm-arg=--moe-backend=triton --flavor h200 --train-flavor h200 --recipe-attention --hf-home /tmp/hf
   --secret WHITECIRCLE_API_KEY --trainer-arg rollout_connection_timeout=1800)
B=hf://buckets/<you>/halo-runs

python3 $L grpo --namespace <you> --model google/gemma-4-26B-A4B-it --run-name gemma4-26b-a4b-grpo-v1 \
  "${G[@]}" --trainer-arg learning_rate=5e-6 --trainer-arg max_steps=25 --timeout 4h --submit
python3 $L merge --namespace <you> --model /outputs/gemma4-26b-a4b-grpo-v1/grpo/checkpoint-25 \
  --run-name gemma4-26b-a4b-grpo-v1-step25 --export-flavor cpu-xl --submit

python3 $L grpo --namespace <you> --pull-model $B/gemma4-26b-a4b-grpo-v1-step25/merged \
  --publish-to $B/gemma4-26b-a4b-grpo-v2 --storage-limit-gb <your cap> --run-name gemma4-26b-a4b-grpo-v2 \
  "${G[@]}" --trainer-arg max_steps=50 --trainer-arg save_steps=25 --timeout 6h --submit
python3 $L merge --namespace <you> --pull-model $B/gemma4-26b-a4b-grpo-v1-step25/merged \
  --model /outputs/gemma4-26b-a4b-grpo-v2/grpo/checkpoint-50 --run-name gemma4-26b-a4b-grpo-v2-step50 \
  --export-flavor cpu-xl --submit

python3 $L grpo --namespace <you> --pull-model $B/gemma4-26b-a4b-grpo-v2-step50/merged \
  --publish-to $B/gemma4-26b-a4b-grpo-v3 --storage-limit-gb <your cap> --run-name gemma4-26b-a4b-grpo-v3 \
  "${G[@]}" --trainer-arg max_steps=50 --trainer-arg save_steps=25 --timeout 6h --submit
python3 $L merge --namespace <you> --pull-model $B/gemma4-26b-a4b-grpo-v2-step50/merged \
  --model /outputs/gemma4-26b-a4b-grpo-v3/grpo/checkpoint-50 --run-name gemma4-26b-a4b-grpo-v3-step50 \
  --export-flavor cpu-xl --submit
```

`--pull-model` reads with the token in `SOURCE_HF_TOKEN`, and so does `--publish-to` when the bucket belongs to
another account. The training data is built in the trainer job by
`scripts/environments/mference_assistant/build_assistant_dataset.py`, and a copy is in
`LordNeel/halo-ft-gemma-data`.

## Third-party materials

- `google/gemma-4-26B-A4B-it`, under Apache 2.0.
- Halo, which this work extends, including the fixed Gemma 4 chat template from its competition branch.
- White Circle's policy API, as a reward term.
- Store, product and booking pages scraped with Firecrawl, kept as extracted facts in
  `mference_assistant/sources/eval-firecrawl/`.
- lm-eval 0.4.13 for IFEval and GSM8K.

Nothing else: the environment, its tasks, grader and dataset builder are ours.

## Platforms used

- HF Jobs ran all training and every eval of this track on H200 GPUs, with merges on CPU jobs and checkpoints in HF
  buckets. v1, v2 and v3 trained on a second account and copied their checkpoints back to the first.
- White Circle judged the final reply of every rollout, 4,000 replies over the 125 steps against five policies, as a
  reward term of weight 0.5. We called its API from the trainer. 4 checks failed, all in v1, and none in v2 or v3.
- Firecrawl scraped the store, booking and maker pages behind the real-page errands, with its scrape endpoint's JSON
  extraction. We built that slice for our ft-hf submission and reused it here unchanged; this track made no new
  Firecrawl calls.
