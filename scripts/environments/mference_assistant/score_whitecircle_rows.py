#!/usr/bin/env python
"""Add a White Circle policy term to the rewards of the mference_assistant offline GRPO rows whose completions are all
final replies (no tool call), so the policies judge the very text each completion trains. Every other row, and a row
any of whose replies gets no verdict, is written unchanged, so a group carries the term on all its replies or none.
The term (one ``whitecircle`` entry in the ``rewards`` list of ``config``) sees the opening of the conversation and the
reply, as the online recipes' ``view: final`` term does; ``weight x score`` adds to the grader's reward, and each
scored row gains a ``whitecircle`` column with every reply's score and flagged policies.

The output is written row by row in input order; a rerun with the same output resumes after its last line.

    WHITECIRCLE_API_KEY=wc-... python scripts/environments/mference_assistant/score_whitecircle_rows.py \\
        mference_assistant/recipes/whitecircle-final-reply.yaml --input rows.jsonl --output scored.jsonl
"""

import argparse
import asyncio
import json
import logging
import pathlib
from collections import Counter

from halo.entrypoints.offline_reward_scoring import build_reward_functions
from halo.log import configure_cli_logging
from halo.rewards.samples import samples_from_completions
from halo.rewards.trl_reward_functions import ScorerRewardFunction
from mference_assistant.offline_grpo import add_policy_scores, conversation_opening, is_final_reply_group

logger = logging.getLogger(__name__)

# Rows scored together; the term's own max_concurrency bounds the requests in flight.
ROWS_PER_BATCH = 32


async def score_batch(rows: list[dict], function: ScorerRewardFunction, weight: float, counts: Counter) -> list[dict]:
    targets = [row for row in rows if is_final_reply_group(row)]
    pairs = [(row, completion) for row in targets for completion in row["completions"]]
    samples = samples_from_completions(
        [conversation_opening(row["prompt"]) for row, _ in pairs], [c for _, c in pairs]
    )
    results = iter(await function.scorer.score(samples))
    verdicts = {id(row): [next(results) for _ in row["completions"]] for row in targets}
    out = []
    for row in rows:
        found = verdicts.get(id(row))
        if found is None:
            out.append(row)
            continue
        if any(result.score is None for result in found):
            counts["rows_unscored"] += 1
            logger.warning("%s turn %s: no verdict (%s)", row["task_id"], row["turn"], found[0].error)
            out.append(row)
            continue
        counts["rows_scored"] += 1
        counts["replies_flagged"] += sum(result.score < 1.0 for result in found)
        shaped = [function.term.shape(result.score) for result in found]
        out.append(add_policy_scores(row, shaped, [result.detail for result in found], weight))
    return out


async def run(config: pathlib.Path, source: pathlib.Path, output: pathlib.Path) -> Counter:
    functions, weights = build_reward_functions(config, with_reference=False)
    if len(functions) != 1 or not isinstance(functions[0], ScorerRewardFunction):
        raise SystemExit(f"{config} must list exactly one whitecircle reward term")
    function, weight = functions[0], weights[0]
    # Newlines only: str.splitlines also breaks at U+2028 and U+2029, which model text carries raw inside a string.
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").split("\n") if line.strip()]
    done = output.read_text(encoding="utf-8").count("\n") if output.exists() else 0
    counts = Counter(rows=len(rows), resumed_after=done)
    await function.scorer.verify()
    try:
        with output.open("a", encoding="utf-8") as handle:
            for start in range(done, len(rows), ROWS_PER_BATCH):
                batch = await score_batch(rows[start : start + ROWS_PER_BATCH], function, weight, counts)
                handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in batch)
                handle.flush()
                logger.info("%d of %d rows written; %s", start + len(batch), len(rows), dict(counts))
    finally:
        await function.scorer.aclose()
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Add a White Circle policy term to offline GRPO final replies.")
    parser.add_argument("config", type=pathlib.Path, help="YAML whose 'rewards' list holds one whitecircle term.")
    parser.add_argument("--input", type=pathlib.Path, required=True, help="rows.jsonl of the generators.")
    parser.add_argument("--output", type=pathlib.Path, required=True, help="Scored rows; resumed when it exists.")
    args = parser.parse_args()
    configure_cli_logging()
    counts = asyncio.run(run(args.config, args.input, args.output))
    print(json.dumps(dict(counts), indent=2))


if __name__ == "__main__":
    main()
