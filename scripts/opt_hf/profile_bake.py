"""Where the packed raw-text bake of the CPU reference rows spends its time, in one process over the first rows of the
pinned sample: a cProfile of each stage (tokenize map, rejected-row filter, pack, write), and the encode rate of the
row map's per-row tokenizer call beside batched calls of the same tokenizer, whose ids it checks are identical. Writes
``profile.json`` and one ``<stage>.txt`` per stage to ``--out``.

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

from halo.configs.parser import HaloArgumentParser
from halo.data.pipeline.coordinated_map import coordinated_pack, scratch_dataset_maps
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, load_input_dataset, load_tokenizer
from halo.data.preprocessed.tokenization import tokenize_dataset

CONFIG = "scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml"
STAT_LINES = 45


def _parse(sample: str, model_dir: str, output: str) -> tuple[PrepareDatasetArguments, PreprocessingConfig]:
    text = Path(CONFIG).read_text()
    for name, value in {"REF_DATA": sample, "REF_MODEL_DIR": model_dir, "REF_OUTPUT_DIR": output}.items():
        text = text.replace(f"${{{name}}}", value)
    rendered = Path(output) / "config.yaml"
    rendered.parent.mkdir(parents=True, exist_ok=True)
    rendered.write_text(text)
    parser = HaloArgumentParser((PrepareDatasetArguments, PreprocessingConfig))
    return parser.parse_dict(parser.load_values([str(rendered)]) | {"num_proc": 1})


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


def _encode_rates(tokenizer, texts: list[str]) -> dict:
    """Tokens per second of the row map's own call and of batched calls over ``texts``, one thread each and each on a
    cold copy of the tokenizer; every way must give the row map's ids."""
    ways = {
        "per_row_call": lambda t: [t(x, add_special_tokens=False, truncation=False)["input_ids"] for x in texts],
        "batched_call": lambda t: t(texts, add_special_tokens=False, truncation=False)["input_ids"],
        "backend_encode_batch": lambda t: [
            e.ids for e in t.backend_tokenizer.encode_batch(texts, add_special_tokens=False)
        ],
        "backend_encode_batch_fast": lambda t: [
            e.ids for e in t.backend_tokenizer.encode_batch_fast(texts, add_special_tokens=False)
        ],
        "backend_encode_per_row": lambda t: [
            t.backend_tokenizer.encode(x, add_special_tokens=False).ids for x in texts
        ],
    }
    rates, reference = {"tokenizers": tokenizers.__version__}, None
    for name, way in ways.items():
        copy = _fresh(tokenizer)
        began = time.perf_counter()
        ids = way(copy)
        seconds = time.perf_counter() - began
        reference = ids if reference is None else reference
        tokens = sum(map(len, ids))
        rates[name] = {
            "seconds": round(seconds, 3),
            "tokens_per_second": round(tokens / seconds),
            "same_ids": ids == reference,
        }
    for capacity in (100_000, 1_000_000):
        backend = _with_bpe_cache(_fresh(tokenizer).backend_tokenizer, capacity)
        began = time.perf_counter()
        ids = [e.ids for e in backend.encode_batch_fast(texts, add_special_tokens=False)]
        seconds = time.perf_counter() - began
        rates[f"encode_batch_fast_cache_{capacity}"] = {
            "seconds": round(seconds, 3),
            "tokens_per_second": round(sum(map(len, ids)) / seconds),
            "same_ids": ids == reference,
        }
    # What the map's Arrow writer pays to turn the row map's Python lists into a column.
    began = time.perf_counter()
    pa.array(reference, type=pa.list_(pa.int32()))
    rates["arrow_from_lists_s"] = round(time.perf_counter() - began, 3)
    return rates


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
    parser.add_argument("--encode-only", action="store_true", help="skip the stage profiles")
    args = parser.parse_args()
    if os.environ.get("TOKENIZERS_PARALLELISM") != "false":
        raise SystemExit("set TOKENIZERS_PARALLELISM=false: the rates compare one thread each")
    args.out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="profile-bake-"))
    prepare_args, config = _parse(args.sample, args.model_dir, str(work))

    tokenizer, load_s = _profiled("load_tokenizer", args.out, lambda: load_tokenizer(config))
    dataset, sample_s = _profiled("load_sample", args.out, lambda: load_input_dataset(prepare_args)["train"])
    result = {"stage_seconds": {"load_tokenizer": load_s, "load_sample": sample_s}}
    if not args.encode_only:
        result |= _profile_stages(
            dataset.select(range(min(args.rows, len(dataset)))), tokenizer, config, work, args.out
        )
    result["encode"] = _encode_rates(tokenizer, list(dataset.select(range(args.encode_rows))["text"]))
    (args.out / "profile.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
