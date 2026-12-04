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
import pstats
import tempfile
import time
from pathlib import Path

import pyarrow as pa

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


def _encode_rates(tokenizer, texts: list[str]) -> dict:
    """Tokens per second of the row map's own call and of batched calls over ``texts``, one thread each; every way
    must give the row map's ids."""
    backend = tokenizer.backend_tokenizer
    ways = {
        "per_row_call": lambda: [tokenizer(t, add_special_tokens=False, truncation=False)["input_ids"] for t in texts],
        "batched_call": lambda: tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"],
        "backend_encode_batch": lambda: [e.ids for e in backend.encode_batch(texts, add_special_tokens=False)],
    }
    if hasattr(backend, "encode_batch_fast"):
        ways["backend_encode_batch_fast"] = lambda: [
            e.ids for e in backend.encode_batch_fast(texts, add_special_tokens=False)
        ]
    rates, reference = {}, None
    for name, way in ways.items():
        began = time.perf_counter()
        ids = way()
        seconds = time.perf_counter() - began
        reference = ids if reference is None else reference
        tokens = sum(map(len, ids))
        rates[name] = {
            "seconds": round(seconds, 3),
            "tokens_per_second": round(tokens / seconds),
            "same_ids": ids == reference,
        }
    # What the map's Arrow writer pays to turn the row map's Python lists into a column.
    began = time.perf_counter()
    pa.array(reference, type=pa.list_(pa.int32()))
    rates["arrow_from_lists_s"] = round(time.perf_counter() - began, 3)
    return rates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sample", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=20_000)
    args = parser.parse_args()
    if os.environ.get("TOKENIZERS_PARALLELISM") != "false":
        raise SystemExit("set TOKENIZERS_PARALLELISM=false: the rates compare one thread each")
    args.out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="profile-bake-"))
    prepare_args, config = _parse(args.sample, args.model_dir, str(work))

    tokenizer, load_s = _profiled("load_tokenizer", args.out, lambda: load_tokenizer(config))
    dataset, sample_s = _profiled("load_sample", args.out, lambda: load_input_dataset(prepare_args)["train"])
    dataset = dataset.select(range(min(args.rows, len(dataset))))
    stages = {"load_tokenizer": load_s, "load_sample": sample_s}
    with scratch_dataset_maps(str(work / "maps")):
        tokenized, stages["tokenize_and_filter"] = _profiled(
            "tokenize_and_filter", args.out, lambda: tokenize_dataset(dataset, tokenizer, config, "train")
        )
        packed, stages["pack"] = _profiled(
            "pack",
            args.out,
            lambda: coordinated_pack(
                tokenized, seq_length=config.max_length, strategy=config.packing_strategy, num_proc=1
            ),
        )
        _, stages["write"] = _profiled("write", args.out, lambda: packed.save_to_disk(str(work / "prepared")))
    texts = dataset["text"]
    result = {
        "rows": len(dataset),
        "tokens": int(sum(len(ids) for ids in tokenized["input_ids"])),
        "packed_rows": len(packed),
        "stage_seconds": stages,
        "encode": _encode_rates(tokenizer, texts),
    }
    (args.out / "profile.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
