"""Where the packed raw-text bake of the CPU reference rows spends its time, in one process over the first rows of the
pinned sample: a cProfile of each stage (tokenize map, pack, write), and the encode rate of the row map's tokenizer
call beside other calls of the same tokenizer, whose ids it checks are identical. ``--timeline`` instead runs the whole
sample's tokenize map on the row's 16 pinned workers and records every batch each worker maps, with a cProfile of the
main process. Writes ``profile.json`` (or ``timeline.json``) and one ``<stage>.txt`` per stage to ``--out``.

    python scripts/opt_hf/profile_bake.py --sample <sample.parquet> --model-dir <tokenizer snapshot> --out <dir>
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import pickle
import pstats
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import tokenizers
from tokenizers import Tokenizer
from tokenizers.models import BPE

import halo.data.preprocessed.tokenization as tokenization
from halo.configs.parser import HaloArgumentParser
from halo.data.pipeline.coordinated_map import coordinated_pack, scratch_dataset_maps
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, load_input_dataset, load_tokenizer
from halo.data.preprocessed.tokenization import tokenize_dataset

CONFIG = "scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml"
STAT_LINES = 45
WORKERS = 16


def _parse(
    sample: str, model_dir: str, output: str, num_proc: int = 1
) -> tuple[PrepareDatasetArguments, PreprocessingConfig]:
    text = Path(CONFIG).read_text()
    for name, value in {"REF_DATA": sample, "REF_MODEL_DIR": model_dir, "REF_OUTPUT_DIR": output}.items():
        text = text.replace(f"${{{name}}}", value)
    rendered = Path(output) / "config.yaml"
    rendered.parent.mkdir(parents=True, exist_ok=True)
    rendered.write_text(text)
    parser = HaloArgumentParser((PrepareDatasetArguments, PreprocessingConfig))
    return parser.parse_dict(parser.load_values([str(rendered)]) | {"num_proc": num_proc})


def _profiled(name: str, out: Path, work):
    """``work()``'s result and wall seconds, its cProfile written to ``out/<name>.txt`` by total and cumulative time."""
    profile = cProfile.Profile()
    began = time.perf_counter()
    result = profile.runcall(work)
    seconds = time.perf_counter() - began
    report = io.StringIO()
    for order in ("tottime", "cumulative"):
        report.write(f"===== {name} by {order}: {seconds:.2f} s wall\n")
        pstats.Stats(profile, stream=report).sort_stats(order).print_stats(STAT_LINES)
    (out / f"{name}.txt").write_text(report.getvalue())
    return result, round(seconds, 3)


def _fresh(tokenizer):
    """A copy with a cold BPE cache, as each map worker unpickles its own."""
    return pickle.loads(pickle.dumps(tokenizer))


def _with_bpe_cache(backend: Tokenizer, capacity: int) -> Tokenizer:
    """``backend`` rebuilt with a BPE word cache of ``capacity`` words; same vocabulary, merges and options."""
    model = json.loads(backend.to_str())["model"]
    copy = Tokenizer.from_str(backend.to_str())
    copy.model = BPE(
        vocab=model["vocab"],
        merges=[tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in model["merges"]],
        cache_capacity=capacity,
        dropout=model.get("dropout"),
        unk_token=model.get("unk_token"),
        continuing_subword_prefix=model.get("continuing_subword_prefix"),
        end_of_word_suffix=model.get("end_of_word_suffix"),
        fuse_unk=model.get("fuse_unk", False),
        byte_fallback=model.get("byte_fallback", False),
        ignore_merges=model.get("ignore_merges", False),
    )
    return copy


def _encode_rates(tokenizer, texts: list[str], rounds: int) -> dict:
    """Seconds of each way to encode ``texts`` on one thread, each on a cold copy of the tokenizer, in ``rounds``
    interleaved rounds; every way must give the row map's ids. Then what turning the ids into the map's output costs."""
    eos = tokenizer.eos_token_id
    # Each way: what it encodes with, built from a cold copy outside the clock, and the call that is timed.
    ways = {
        "hf_batched_call": (
            lambda t: t,
            lambda t: t(texts, add_special_tokens=False, truncation=False)["input_ids"],
        ),
        "backend_encode_batch": (
            lambda t: t.backend_tokenizer,
            lambda b: [e.ids for e in b.encode_batch(texts, add_special_tokens=False)],
        ),
        "backend_encode_batch_fast": (
            lambda t: t.backend_tokenizer,
            lambda b: [e.ids for e in b.encode_batch_fast(texts, add_special_tokens=False)],
        ),
        "cache_100k_encode_batch_fast": (
            lambda t: _with_bpe_cache(t.backend_tokenizer, 100_000),
            lambda b: [e.ids for e in b.encode_batch_fast(texts, add_special_tokens=False)],
        ),
    }
    seconds, reference = {name: [] for name in ways}, None
    same = dict.fromkeys(ways, True)
    for _ in range(rounds):
        for name, (prepare, way) in ways.items():
            encoder = prepare(_fresh(tokenizer))
            began = time.perf_counter()
            ids = way(encoder)
            seconds[name].append(round(time.perf_counter() - began, 3))
            reference = ids if reference is None else reference
            same[name] &= ids == reference
    tokens = sum(map(len, reference))
    rates = {
        "tokenizers": tokenizers.__version__,
        "documents": len(texts),
        "tokens": tokens,
        "ways": {
            name: {"seconds": times, "best_tokens_per_second": round(tokens / min(times)), "same_ids": same[name]}
            for name, times in seconds.items()
        },
    }
    began = time.perf_counter()
    with_eos = [ids + [eos] for ids in reference]
    rates["append_eos_s"] = round(time.perf_counter() - began, 3)
    began = time.perf_counter()
    masks = [[1] * len(ids) for ids in with_eos]
    rates["attention_mask_lists_s"] = round(time.perf_counter() - began, 3)
    began = time.perf_counter()
    pa.array(with_eos, type=pa.list_(pa.int32()))
    rates["arrow_input_ids_s"] = round(time.perf_counter() - began, 3)
    began = time.perf_counter()
    pa.array(masks, type=pa.list_(pa.int8()))
    rates["arrow_attention_mask_s"] = round(time.perf_counter() - began, 3)
    return rates


def _timed_processor(build, log_dir: str):
    """``build`` with its batch map wrapped to append each batch's pid, start, end, rows and output tokens to
    ``log_dir/<pid>.jsonl``."""

    def build_timed(*args, **kwargs):
        process_batch = build(*args, **kwargs)

        def timed_batch(batch):
            began = time.time()
            out = process_batch(batch)
            ended = time.time()
            rows = len(next(iter(batch.values())))
            with open(os.path.join(log_dir, f"{os.getpid()}.jsonl"), "a") as log:
                log.write(json.dumps([began, ended, rows, sum(map(len, out["input_ids"]))]) + "\n")
            return out

        return timed_batch

    return build_timed


def _timeline(prepare_args, config: PreprocessingConfig, work: Path, out: Path) -> dict:
    """The whole sample's tokenize map on ``WORKERS`` workers pinned to the first ``WORKERS`` CPUs, as the row runs
    it: per worker, when its first batch began and its last ended relative to the map's start, the seconds inside the
    batch map and between batches, and its tokens; with a cProfile of the main process."""
    cpus = sorted(os.sched_getaffinity(0))[:WORKERS]
    for thread in os.listdir("/proc/self/task"):
        os.sched_setaffinity(int(thread), cpus)
    log_dir = work / "timeline"
    log_dir.mkdir()
    tokenizer = load_tokenizer(config)
    began = time.time()
    dataset = load_input_dataset(prepare_args)["train"]
    loaded = time.time()
    tokenization.build_text_row_processor = _timed_processor(tokenization.build_text_row_processor, str(log_dir))
    with scratch_dataset_maps(str(work / "maps")):
        map_began = time.time()
        tokenized, map_seconds = _profiled("timeline_main", out, lambda: tokenize_dataset(dataset, tokenizer, config))
        map_ended = time.time()
    workers = []
    for path in sorted(log_dir.iterdir()):
        batches = sorted(json.loads(line) for line in path.read_text().splitlines())
        inside = sum(end - start for start, end, _, _ in batches)
        span = batches[-1][1] - batches[0][0]
        workers.append(
            {
                "pid": int(path.stem),
                "batches": len(batches),
                "rows": sum(b[2] for b in batches),
                "tokens": sum(b[3] for b in batches),
                "first_batch_start_s": round(batches[0][0] - map_began, 3),
                "last_batch_end_s": round(batches[-1][1] - map_began, 3),
                "inside_map_fn_s": round(inside, 3),
                "between_batches_s": round(span - inside, 3),
                "batch_seconds": [round(end - start, 3) for start, end, _, _ in batches],
            }
        )
    return {
        "cpus": cpus,
        "load_dataset_s": round(loaded - began, 3),
        "map_s": map_seconds,
        "map_wall_s": round(map_ended - map_began, 3),
        "rows_out": len(tokenized),
        "workers": workers,
    }


def _profile_stages(dataset, tokenizer, config: PreprocessingConfig, work: Path, out: Path) -> dict:
    """Each bake stage over ``dataset`` in one process, profiled."""
    stages = {}
    with scratch_dataset_maps(str(work / "maps")):
        tokenized, stages["tokenize_and_filter"] = _profiled(
            "tokenize_and_filter", out, lambda: tokenize_dataset(dataset, tokenizer, config, "train")
        )
        packed, stages["pack"] = _profiled(
            "pack",
            out,
            lambda: coordinated_pack(
                tokenized, seq_length=config.max_length, strategy=config.packing_strategy, num_proc=1
            ),
        )
        _, stages["write"] = _profiled("write", out, lambda: packed.save_to_disk(str(work / "prepared")))
    return {
        "rows": len(dataset),
        "tokens": int(sum(len(ids) for ids in tokenized["input_ids"])),
        "packed_rows": len(packed),
        "profiled_stage_seconds": stages,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sample", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--encode-rows", type=int, default=5_000)
    parser.add_argument("--encode-rounds", type=int, default=3)
    parser.add_argument("--encode-only", action="store_true", help="skip the stage profiles")
    parser.add_argument("--timeline", action="store_true", help="only the 16-worker map's timeline")
    args = parser.parse_args()
    if os.environ.get("TOKENIZERS_PARALLELISM") != "false":
        raise SystemExit("set TOKENIZERS_PARALLELISM=false: the rates compare one thread each")
    args.out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="profile-bake-"))
    if args.timeline:
        prepare_args, config = _parse(args.sample, args.model_dir, str(work), num_proc=WORKERS)
        result = _timeline(prepare_args, config, work, args.out)
        (args.out / "timeline.json").write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "workers"}, indent=1))
        for worker in result["workers"]:
            print(json.dumps({k: v for k, v in worker.items() if k != "batch_seconds"}))
        return
    prepare_args, config = _parse(args.sample, args.model_dir, str(work))

    tokenizer, load_s = _profiled("load_tokenizer", args.out, lambda: load_tokenizer(config))
    dataset, sample_s = _profiled("load_sample", args.out, lambda: load_input_dataset(prepare_args)["train"])
    result = {"stage_seconds": {"load_tokenizer": load_s, "load_sample": sample_s}}
    if not args.encode_only:
        result |= _profile_stages(
            dataset.select(range(min(args.rows, len(dataset)))), tokenizer, config, work, args.out
        )
    texts = list(dataset.select(range(args.encode_rows))["text"])
    result["encode"] = _encode_rates(tokenizer, texts, args.encode_rounds)
    (args.out / "profile.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
