---
title: Faster raw-text dataset preparation in Halo
emoji: ⚡
colorFrom: gray
colorTo: gray
sdk: static
app_file: index.html
pinned: false
short_description: Halo opt-hf, 1.3255x raw-text bake throughput on 16 CPUs
---

# Faster raw-text dataset preparation in Halo

Team lead: @NeelM0906

Halo's packed raw-text bake runs 1.3255 times as fast with two changes to its tokenize step: 3,099.1 rows/s at the base commit and 4,107.8 rows/s with the change. The batches it writes are bit-identical to the base commit's. The work is a Halo Competition submission on the `opt-hf` track, category `data-processing`, measured on the reference row `qwen3-4b-data-processing-cpu16`. The code is on the [`opt-hf` branch of our Halo fork](https://github.com/NeelM0906/halo/tree/opt-hf).

## What changed and why

`prepare_dataset.py --mode text --pack_sequences` turns raw documents into packed training rows. It runs four steps over a split: a tokenize map, a filter that drops empty documents, packing, and the write. I profiled the bake with cProfile in one process, over the first 20,000 rows of the row's FineWeb-Edu sample. The tokenize map took most of the time, and the filter pass came second, because it reads and rewrites the whole tokenized split to drop the documents that tokenized to nothing.

Each of the two changes takes out one of those costs. Both live in `halo/data/pipeline/text_rows.py` and `halo/data/preprocessed/tokenization.py`.

1. The map drops empty documents itself. The raw-text map is now batched, so it can return fewer rows than it reads, and it leaves out a document that is empty or tokenizes to nothing. With the empty documents already gone, a raw-text bake skips the filter pass. A worker whose shard holds only empty documents writes no row from which `datasets` could infer a column type, so the map pins its output features at the widths `datasets` infers anyway: int32 `input_ids` and int8 `attention_mask`. A split that ends up empty still raises, and the error names empty documents as its cause.
2. The map sends the documents of each batch to the tokenizer in one call, in place of one call per document. The Rust tokenizer encodes a list faster than it encodes the same documents one by one, and it gives the same ids. Truncation and the EOS token are applied per document afterward, as before.

## Results

All numbers come from the benchmark kit's `compare.py run`, which launches the base commit and the change in turn on one machine and checks that both write the same batches.

| Comparison | Base rows/s | With the change rows/s | Gain |
|---|---|---|---|
| Base commit `f08583f6` vs the submitted code `601216d9` | 3,099.1 | 4,107.8 | 1.3255 (+32.55%) |
| First change `4fdb8cb1` vs both changes `601216d9` | 3,712.4 | 4,106.8 | 1.106 (+10.6%) |

The first row is the headline in `submission.yaml`. The second row measures the batched tokenizer call on its own, against a base that already holds the in-map drop. The two rows come from separate jobs, so their base numbers differ.

Both runs used the same conditions. The machine was CPU only, with 16 map workers pinned to CPUs 0-15. Each launch was a cold run of the whole sample, with one discarded warm-up launch per side and 3 interleaved repeats per side. The kit's four checks passed on every repeat: inputs, batch_digests, cold_launches and whole_launch. `batch_digests` hashes every block of 256 output rows on both sides, so a match means the training data did not change.

In the headline run, the median seconds from launch to exit went from 47.8 at the base to 39.8 with the change. The kit's noise margin, from the spread of the repeats, was 4.51% for the headline run and 3.68% for the second comparison. Both gains are outside it.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Run it from the root of a checkout, inside the Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. It needs no GPU and no token. Its last line starts with `REFERENCE_RESULT`, and on the base commit and on the submitted commit it holds the same `batch_digests_sha256`. From a fresh clone with an empty HF cache and data root, download included, it took 68.4 s on the submitted commit and 75.3 s on the base commit. That was one run each, on the machine described in Platforms used.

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
- I measured one row: Qwen3's tokenizer, 16 map workers, CPU only. I did not measure the tokenization row, other tokenizers, other worker counts or a GPU host.
- A batched map holds one batch of documents and their ids in memory at once, where the per-row map held one document. I did not measure peak memory.
- The machine has no GPU, so the submission's `run.hardware` field, which accepts only GPU types, is empty.

## Platforms used

- **HuggingFace Jobs** ran every measurement and test: the profile, the comparisons, the reproduce check and the CPU test suites. The image was `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, with the checkout cloned over `/workspace`. Comparisons ran on the `cpu-performance` flavor: 32 vCPUs, AMD EPYC 7R13, the kit pinning 16. Early runs used the 16-vCPU `cpu-xl` flavor, but its repeats varied too much to resolve a gain, so no reported number comes from it. In all, 14 jobs from the account's job list: 5 on `cpu-xl` for 97.4 minutes of recorded run time, and 9 on `cpu-performance` for 55.9 minutes, plus a cancelled `cpu-performance` job with no recorded duration, about 11 minutes by its log. At the listed prices of $1.00 and $1.90 an hour that comes to about $3.80.
- **A private HuggingFace Storage Bucket** held each job's results, which were synced back after the job.
- **Claude Code** (model `claude-opus-5-5`) wrote the code, ran the jobs and drafted this text. The session log, with secrets and personal details redacted, is in `competition/trajectories/opt-hf-trajectories.tar.gz` on the branch.

No partner platform was used.
