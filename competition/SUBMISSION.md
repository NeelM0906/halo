# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): qwen3-4b-data-processing-cpu16
- Best-use tracks: none
- Team lead: @NeelM0906
- Branch of the public fork that holds the final code: `opt-hf` (not pushed to the public fork yet)
- Trajectories: `competition/trajectories/opt-hf-trajectories.tar.gz`, the Claude Code session with secrets and personal details redacted
- Writeup: `competition/writeup/`, kept on a private HuggingFace Space until it is published

## What changed and why

Two changes to the raw-text (`--mode text`) tokenize step of `prepare_dataset.py`, in `halo/data/pipeline/text_rows.py` and `halo/data/preprocessed/tokenization.py`.

- The tokenize map is batched and leaves an empty document out itself, so no `filter` pass reads and rewrites the whole tokenized split a second time.
- The map pins its output features at the widths `datasets` infers (int32 ids, int8 mask). A worker whose shard holds only empty documents still writes the same schema.
- Each map batch's documents go to the tokenizer in one call rather than one call per document. The fast tokenizer encodes a batch faster and gives the same ids.

Truncation, EOS and the error for a split left empty behave as before. The bake writes batches bit-identical to the base commit's.

## Result

3,099.1 rows/s at `base_commit`, 4,107.8 rows/s with the change: a gain of 1.3255 (+32.55%). The row is `qwen3-4b-data-processing-cpu16`, the packed raw-text bake of the pinned FineWeb-Edu sample with the Qwen3-4B-Instruct-2507 tokenizer.

- Conditions: CPU only, 16 map workers pinned to CPUs 0-15, one cold run of the whole sample per launch, one discarded warm-up per side, 3 interleaved repeats per side.
- Checks: inputs, batch_digests, cold_launches and whole_launch passed on every repeat.
- Machine: a HuggingFace Jobs cpu-performance machine with no GPU (AMD EPYC 7R13, 32 vCPUs), so `run.hardware` is empty.

| Point | Base rows/s | With the change |
|---|---|---|
| whole sample | 3,099.1 | 4,107.8 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

It needs no GPU. From a fresh clone with an empty HF cache and data root, download included, it took 1.14 minutes. It prints the same `batch_digests_sha256` on `base_commit` and on the change.

## What it builds on

Nothing.

## Limits

- Only the raw-text bake (`--mode text`) changes. Chat and instruction bakes keep the per-row map and the filter pass.
- Measured on one row, `qwen3-4b-data-processing-cpu16`. The tokenization row and GPU hosts were not measured.
- A batched map holds one batch of documents and their ids in memory at once, where the per-row map held one document.

## Acknowledgment

- Rules read and accepted by: @NeelM0906, 2026-12-04
