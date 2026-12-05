---
title: Faster raw-text dataset preparation in Halo
emoji: ⚡
colorFrom: gray
colorTo: gray
sdk: static
app_file: index.html
pinned: false
short_description: Halo opt-hf, 1.5637x raw-text bake throughput on 16 CPUs
---

# Faster raw-text dataset preparation in Halo

Team lead: @NeelM0906

Halo's packed raw-text bake runs 1.5637 times as fast with four changes to its tokenize step: 3,077.3 rows/s at the base commit and 4,812.1 rows/s with the change. The batches it writes are bit-identical to the base commit's. The work is a Halo Competition submission on the `opt-hf` track, category `data-processing`, measured on the reference row `qwen3-4b-data-processing-cpu16`. The code is on the [`opt-hf` branch of our Halo fork](https://github.com/NeelM0906/halo/tree/opt-hf).

## What changed and why

`prepare_dataset.py --mode text --pack_sequences` turns raw documents into packed training rows. It runs four steps over a split: a tokenize map, a filter that drops empty documents, packing, and the write. I profiled the bake with cProfile in one process, over the first 20,000 rows of the row's FineWeb-Edu sample. The tokenize map took most of the time, and the filter pass came second, because it reads and rewrites the whole tokenized split to drop the documents that tokenized to nothing.

The first two changes came out of that profile.

1. The map drops empty documents itself. The raw-text map is now batched, so it can return fewer rows than it reads, and it leaves out a document that is empty or tokenizes to nothing. With the empty documents already gone, a raw-text bake skips the filter pass. A worker whose shard holds only empty documents writes no row from which `datasets` could infer a column type, so the map pins its output features at the widths `datasets` infers anyway: int32 `input_ids` and int8 `attention_mask`. A split that ends up empty still raises, and the error names empty documents as its cause.
2. The map sends the documents of each batch to the tokenizer in one call, in place of one call per document. The Rust tokenizer encodes a list faster than it encodes the same documents one by one, and it gives the same ids. Truncation and the EOS token are applied per document afterward, as before.

I then timed the 16-worker map itself, recording when each worker started and finished each batch. Two costs stood out. No worker started its first batch until about 6 s into the map, because the main process pickles the map's callable, and that callable held the transformers tokenizer, whose vocabulary and merges pickle as Python objects. And the workers finished at different times: `datasets` gives each worker the same number of rows, and the worker that drew the longest documents ran last.

3. The map encodes on the Rust tokenizer directly and pickles only it, which pickles as its JSON. This applies only where the Rust encode gives the tokenizer call's ids: a `TokenizersBackend` whose class keeps the stock encode path, with no truncation or padding set on the backend and `split_special_tokens` matching the backend's setting (`find_direct_encoder` in `halo/model_loading/tokenizer_backend.py`). Any other tokenizer is called as before. The map's cache key reads the Rust tokenizer's content, so the cache still tells tokenizers apart.
4. A text column read from Arrow files maps over row ranges cut to equal text bytes per worker (`coordinated_string_column_map` in `halo/data/pipeline/coordinated_map.py`). Rows, order and the map's cache key are the stock map's. An in-memory dataset keeps the stock map, since a range map would pickle its rows into every worker.

## Results

All numbers come from the benchmark kit's `compare.py run`, which launches the base commit and the change in turn on one machine and checks that both write the same batches.

| Comparison | Base rows/s | With the change rows/s | Gain | Noise margin |
|---|---|---|---|---|
| Base commit `f08583f6` vs all four changes `84ee468a` | 3,077.3 | 4,812.1 | 1.5637 (+56.37%) | 3.56% |
| Change 1 `4fdb8cb1` vs changes 1 and 2 `601216d9` | 3,712.4 | 4,106.8 | 1.106 (+10.6%) | 3.68% |
| Changes 1 and 2 `9ed70ba8` vs changes 1 to 3 `1a3832f3` | 4,102.1 | 4,657.4 | 1.1354 (+13.54%) | 1.44% |
| Changes 1 to 3 `1a3832f3` vs changes 1 to 4 `d07a75a4` | 4,555.2 | 4,972.4 | 1.0916 (+9.16%) | 4.67% |

The first row is the headline in `submission.yaml`. The other rows each measure one change against the commit before it. `9ed70ba8` adds only profiling scripts to `601216d9`. Each row comes from its own job, so the base numbers of rows that share a commit differ.

Every run used the same conditions. The machine was CPU only, with 16 map workers pinned to CPUs 0-15. Each launch was a cold run of the whole sample, with one discarded warm-up launch per side and 3 interleaved repeats per side. The kit's four checks passed on every repeat: inputs, batch_digests, cold_launches and whole_launch. `batch_digests` hashes every block of 256 output rows on both sides, so a match means the training data did not change. The noise margin is the kit's, from the spread of the repeats, and every gain is outside it.

In the headline run, the median seconds from launch to exit went from 47.9 at the base to 36.1 with the change.

I also tried enlarging the Rust tokenizer's BPE cache in each worker. It sped up encoding by about 7.5% in a microbenchmark on the same machine, which is a smaller gain across the whole bake, about the size of the noise margins above. It also needs a private `tokenizers` method, so I left it out and did not measure it with the kit.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Run it from the root of a checkout, inside the Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. It needs no GPU and no token. Its last line starts with `REFERENCE_RESULT`, and on the base commit and on the submitted commit it holds the same `batch_digests_sha256`. From a fresh clone with an empty HF cache and data root, download included, it took 63.9 s on the submitted commit and 76.1 s on the base commit. That was one run each, on the machine described in Platforms used.

To compare both sides with repeats, as the results above do:

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base f08583f65e4bb927f0f3d61d6d16daaa01ef7824 --repeats 3
```

## Third-party models and data

- Tokenizer: `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`. Only its tokenizer files are read, and no model weights.
- Data: the first 100,000 rows of `sample/10BT/000_00000.parquet` from `HuggingFaceFW/fineweb-edu` at revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, as the benchmark kit pins them.
- Libraries, as `result.json` records them: datasets 5.0.1, tokenizers 0.23.1, transformers 5.24.1, pyarrow 24.0.0, Python 3.12.3.

## Limits

- Only the raw-text bake (`--mode text`) changes. Chat and instruction bakes are as fast as before.
- Changes 3 and 4 apply only where their conditions hold: a tokenizer whose Rust encode gives the tokenizer call's ids, and a text column read from Arrow files. Anything else takes the path of changes 1 and 2.
- I measured one row: Qwen3's tokenizer, 16 map workers, CPU only. I did not measure the tokenization row, other tokenizers, other worker counts or a GPU host.
- A batched map holds one batch of documents and their ids in memory at once, where the per-row map held one document. I did not measure peak memory.
- The machine has no GPU, so the submission's `run.hardware` field, which accepts only GPU types, is empty.

## Platforms used

- **HuggingFace Jobs** ran every measurement and test: the profiles, the comparisons, the reproduce check and the CPU test suites. The image was `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, with the checkout cloned over `/workspace`. Comparisons ran on the `cpu-performance` flavor: 32 vCPUs, AMD EPYC 7R13, the kit pinning 16. Early runs used the 16-vCPU `cpu-xl` flavor, but its repeats varied too much to resolve a gain, so no reported number comes from it. In all, 22 jobs from the account's job list: 5 on `cpu-xl` for 97.4 minutes of recorded run time, and 16 on `cpu-performance` for 106.1 minutes, plus a cancelled `cpu-performance` job with no recorded duration, about 11 minutes by its log. At the listed prices of $1.00 and $1.90 an hour that comes to about $5.35.
- **A private HuggingFace Storage Bucket** held each job's results, which were synced back after the job.
- **Claude Code** (model `claude-opus-5-5`) wrote the code, ran the jobs and drafted this text. The session log, with secrets and personal details redacted, is in `competition/trajectories/opt-hf-trajectories.tar.gz` on the branch.

No partner platform was used.
