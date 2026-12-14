---
title: Halo Competition — opt-hf (1.56x CPU)
emoji: ⚡
colorFrom: yellow
colorTo: green
sdk: static
pinned: false
---

# Making Halo's raw-text dataset preparation 1.56x faster on 16 CPUs

Team lead: @NeelM0906

Track: `opt-hf` (`Qwen/Qwen3-4B-Instruct-2507` tokenizer, category `data-processing`, reference row `qwen3-4b-data-processing-cpu16`). Partner tracks: none. Code is on the `opt-hf` branch of our Halo fork (`https://github.com/NeelM0906/halo/tree/opt-hf`).

## Overview

The goal on `opt-hf` was to speed up Halo's packed raw-text dataset bake (`prepare_dataset.py --mode text --pack_sequences`) on CPU while keeping every single output batch bit-identical.

On the default Halo base commit (`f08583f6`), the reference row `qwen3-4b-data-processing-cpu16` (100,000 rows of FineWeb-Edu, 16 pinned CPU workers) processed 3,077.3 rows/s (median wall time 47.9 s). Profiling showed the bake wasting time in four places: a full second `filter` pass rewriting the entire tokenized dataset just to drop empty documents, per-document Python calls into the tokenizer, ~6 seconds spent pickling the Python `transformers` tokenizer's vocab and merges before any worker even started, and tail stragglers caused by splitting workers by equal row count instead of equal text bytes.

Fixing all four lifts throughput from 3,077.3 -> 4,812.1 rows/s — a **1.5637x (+56.37%)** speedup (wall time 47.9 s -> 36.1 s) — with bit-identical `batch_digests_sha256` on every repeat.

## Methods

We profiled first with `cProfile` on 20,000 rows, then instrumented per-worker batch start/end timestamps across all 16 workers to catch multiprocessing startup and load-imbalance costs. Each change was measured individually against the commit before it:

1. **Batched map with inline empty-document drop (`halo/data/pipeline/text_rows.py`):** Switched raw-text tokenization from per-row to batched `map` and dropped empty / zero-token documents inline, eliminating the entire second `filter` pass. Reason we pin explicit Arrow output features (`int32 input_ids`, `int8 attention_mask`): if a worker shard contains only empty documents, `datasets` cannot infer column types from zero rows. Splits that end up empty still raise the same error.
2. **Batched tokenizer calls (`halo/data/preprocessed/tokenization.py`):** Passed each batch's documents to the tokenizer in one list call instead of one call per document (applying truncation and EOS identically afterward). Gain over change 1 alone: 3,712.4 -> 4,106.8 rows/s (**1.106x / +10.6%**).
3. **Direct Rust tokenizer encoding (`halo/model_loading/tokenizer_backend.py`):** Per-worker timing revealed ~6 seconds of main-process dead time pickling the Python `transformers` tokenizer before workers started. `find_direct_encoder` detects compatible `TokenizersBackend` instances (stock encode path, no backend truncation/padding, matching `split_special_tokens`) and pickles only the underlying Rust `tokenizers` object (which serializes as JSON), hashing its content into the cache key. Any other tokenizer falls back to the stock call. Gain over changes 1–2: 4,102.1 -> 4,657.4 rows/s (**1.1354x / +13.54%**).
4. **Byte-balanced Arrow worker sharding (`halo/data/pipeline/coordinated_map.py`):** `datasets` gives each worker equal row counts, so whichever worker draws longer documents finishes last. For text columns backed by Arrow files, `coordinated_string_column_map` cuts worker ranges to equal text bytes while preserving exact row order and cache keys. In-memory datasets stay on the stock map (range mapping would pickle rows into every worker). Gain over changes 1–3: 4,555.2 -> 4,972.4 rows/s (**1.0916x / +9.16%**).

### What we tried and rejected

- **Enlarging the Rust tokenizer's BPE cache per worker (rejected):** Gave ~7.5% faster encoding in an isolated microbenchmark, which translates to a whole-bake gain inside the ~3–4% noise margin, and required calling a private `tokenizers` method. We left it out.

## Results

Measured with `compare.py run qwen3-4b-data-processing-cpu16` on HF Jobs `cpu-performance` (AMD EPYC 7R13, 32 vCPUs, 16 pinned workers, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`), cold whole-sample runs, 1 warm-up + 3 interleaved repeats per side:

| Comparison | Base rows/s | Head rows/s | Gain | Noise margin |
|---|---|---|---|---|
| Base `f08583f6` vs all 4 changes `84ee468a` (headline) | 3,077.3 | 4,812.1 | 1.5637 (+56.37%) | 3.56% |
| Change 1 `4fdb8cb1` vs 1–2 `601216d9` | 3,712.4 | 4,106.8 | 1.106 (+10.6%) | 3.68% |
| Changes 1–2 `9ed70ba8` vs 1–3 `1a3832f3` | 4,102.1 | 4,657.4 | 1.1354 (+13.54%) | 1.44% |
| Changes 1–3 `1a3832f3` vs 1–4 `d07a75a4` | 4,555.2 | 4,972.4 | 1.0916 (+9.16%) | 4.67% |

All 4 CPU checks (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`) passed on every repeat, hashing every 256-row output block identically on both sides. Median launch-to-exit wall time dropped 47.9 s -> 36.1 s. Each ablation row ran in its own job, so shared commits have slightly different base rates across jobs (`9ed70ba8` only adds profiling scripts on top of `601216d9`).

## Limitations

- Applies to raw-text bakes (`--mode text`) only; chat and instruction bakes are unchanged.
- Changes 3 and 4 activate only when their safety checks hold (direct-encodable Rust backend and Arrow-backed text column); other inputs take changes 1–2.
- Measured on 1 row only (`Qwen3-4B-Instruct-2507` tokenizer, 16 CPU workers); other tokenizers, worker counts, tokenization row, and GPU hosts were not benchmarked.
- Batched map holds one batch of documents/ids in memory at once instead of one document; peak RAM was not measured.
- Machine has no GPU, so `run.hardware` is empty in `submission.yaml`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Run from a clean checkout inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (no GPU, no token). Cold from an empty HF cache and data root (download included), it took **63.9 s (1.07 min)** on head vs **76.1 s** on base with identical `batch_digests_sha256` (`competition/artifacts/reproduce/measure-cold-head-and-base.log`). Full 3-repeat compare:

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base f08583f65e4bb927f0f3d61d6d16daaa01ef7824 --repeats 3
```

## Models, data and software

- Tokenizer: `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554` (tokenizer files only, no weights).
- Data: first 100,000 rows of `sample/10BT/000_00000.parquet` from `HuggingFaceFW/fineweb-edu`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`.
- Libraries (`result.json`): `datasets 5.0.1`, `tokenizers 0.23.1`, `transformers 5.24.1`, `pyarrow 24.0.0`, Python 3.12.3.

## Platforms used

- **HuggingFace Jobs** (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) ran all profiles, comparisons, reproduce checks, and CPU test suites: 16 `cpu-performance` jobs (AMD EPYC 7R13, 32 vCPUs, 106.1 min recorded + 1 cancelled ~11 min job) and 5 early `cpu-xl` jobs (97.4 min, discarded from reported results due to high repeat variance), ~22 jobs / ~$5.35 total.
- **HuggingFace Storage Bucket** held job artifacts synced back into `competition/artifacts/`.
- **Claude Code** (`claude-opus-5-5`) wrote the code and ran the jobs; redacted session log is committed at `competition/trajectories/opt-hf-trajectories.tar.gz`.

No partner platform was used (`partner_tracks: []`).

