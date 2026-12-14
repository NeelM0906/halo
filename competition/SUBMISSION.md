# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): qwen3-4b-data-processing-cpu16
- Best-use tracks: none
- X post: https://x.com/LeeNArtim/status/2132322562180874502
- Team lead: @NeelM0906
- Branch of the public fork that holds the final code: `opt-hf`
- Trajectories: `competition/trajectories/opt-hf-trajectories.tar.gz`, the Claude Code session with secrets and personal details redacted
- Writeup: https://huggingface.co/spaces/LordNeel/halo-opt-hf (`competition/writeup/`)

## What changed and why

Four changes to the raw-text (`--mode text`) tokenize step of `prepare_dataset.py`, in `halo/data/pipeline/text_rows.py`, `halo/data/pipeline/coordinated_map.py`, `halo/data/preprocessed/tokenization.py` and `halo/model_loading/tokenizer_backend.py`.

1. The tokenize map is batched and leaves an empty document out itself, so no `filter` pass reads and rewrites the whole tokenized split a second time. The map pins its output features at the widths `datasets` infers (int32 ids, int8 mask), so a worker whose shard holds only empty documents still writes the same schema.
2. Each map batch's documents go to the tokenizer in one call rather than one call per document.
3. Where encoding on the Rust tokenizer gives the tokenizer call's ids, the map encodes on it and pickles only it into the workers. The transformers tokenizer pickles its vocabulary and merges as Python objects, which the main process spent seconds on before any worker started. Any other tokenizer is called as before.
4. A text column read from Arrow files maps over row ranges cut to equal text bytes per worker, in place of equal row counts, so no worker is left holding the longest documents. Rows, order and the map cache key match the stock map.

Truncation, EOS and the error for a split left empty behave as before. The bake writes batches bit-identical to the base commit's.

## Result

3,077.3 rows/s at `base_commit`, 4,812.1 rows/s with the change: a gain of 1.5637 (+56.37%). The row is `qwen3-4b-data-processing-cpu16`, the packed raw-text bake of the pinned FineWeb-Edu sample with the Qwen3-4B-Instruct-2507 tokenizer.

- Conditions: CPU only, 16 map workers pinned to CPUs 0-15, one cold run of the whole sample per launch, one discarded warm-up per side, 3 interleaved repeats per side.
- Checks: inputs, batch_digests, cold_launches and whole_launch passed on every repeat.
- Machine: a HuggingFace Jobs cpu-performance machine with no GPU (AMD EPYC 7R13, 32 vCPUs), so `run.hardware` is empty.

| Point | Base rows/s | With the change |
|---|---|---|
| whole sample | 3,077.3 | 4,812.1 |

Changes 2 to 4 were also measured one at a time, each against the commit before it; `notes` in the manifest has those numbers.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

It needs no GPU. From a fresh clone with an empty HF cache and data root, download included, it took 1.07 minutes. It prints the same `batch_digests_sha256` on `base_commit` and on the change.

## What it builds on

Nothing.

## Limits

- Only the raw-text bake (`--mode text`) changes. Chat and instruction bakes keep the per-row map and the filter pass.
- The direct encoder applies only to a tokenizer whose Rust encode gives the tokenizer call's ids, and the byte-balanced map only to a text column read from Arrow files. Anything else takes the earlier path.
- Measured on one row, `qwen3-4b-data-processing-cpu16`. The tokenization row, other tokenizers, other worker counts and GPU hosts were not measured.
- A batched map holds one batch of documents and their ids in memory at once, where the per-row map held one document. Peak memory was not measured.

## Acknowledgment

- Rules read and accepted by: @NeelM0906, 2026-12-04
