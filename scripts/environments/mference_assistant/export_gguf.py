#!/usr/bin/env python
"""GGUF export of an mference_assistant checkpoint for llama.cpp runtimes: llama.cpp's converter writes BF16, its
quantizer writes the requested type to ``--out``, and a ``.sha256`` lands beside it. Runs where llama.cpp is cloned and
built at the tag its callers pin (the HF Jobs ``gguf`` job of launch_assistant_jobs.py, the Modal ``export_gguf``).

    python scripts/environments/mference_assistant/export_gguf.py --model /outputs/<run>/grpo/checkpoint-<step> \
        --out /outputs/<run>/gguf/<run>-Q4_K_M.gguf --llama-cpp /llama.cpp
"""

import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

from huggingface_hub import snapshot_download

# The converter's tokenizer files. Its pinned transformers 4.x cannot read the transformers-5 tokenizer config a training
# checkpoint carries, so the export takes them from the base model, after checking that the vocabularies agree.
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja")
WEIGHT_FILES = ("*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json")


def _merge_pairs(tokenizer: dict) -> list[tuple[str, ...]]:
    return [tuple(merge.split(" ", 1)) if isinstance(merge, str) else tuple(merge) for merge in tokenizer["merges"]]


def verify_same_vocabulary(checkpoint: pathlib.Path, base: pathlib.Path) -> None:
    """Raises unless the two ``tokenizer.json`` files hold the same vocabulary and merges, and every added token of
    ``base`` sits at the same id in ``checkpoint`` (transformers 5 appends unused audio tokens past them)."""
    trained, reference = json.loads(checkpoint.read_text()), json.loads(base.read_text())
    added = {token["id"]: token["content"] for token in trained["added_tokens"]}
    missing = [token for token in reference["added_tokens"] if added.get(token["id"]) != token["content"]]
    if trained["model"]["vocab"] != reference["model"]["vocab"] or _merge_pairs(trained["model"]) != _merge_pairs(
        reference["model"]
    ):
        raise ValueError(f"{checkpoint} has another vocabulary than {base}: pass the tokenizer it was trained with")
    if missing:
        raise ValueError(f"{checkpoint} lacks {len(missing)} added tokens of {base}, first {missing[0]['content']!r}")


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def export(model: str, tokenizer_from: str, out: pathlib.Path, quant: str, llama_cpp: pathlib.Path) -> pathlib.Path:
    """Writes ``out`` and ``out.sha256`` from ``model`` (a checkpoint directory or a Hub id), with the tokenizer files
    of ``tokenizer_from``. The MTP head is left out (``--no-mtp``), as training neither loads nor updates it."""
    source = pathlib.Path(model)
    if not source.is_dir():
        source = pathlib.Path(snapshot_download(model, allow_patterns=list(WEIGHT_FILES + TOKENIZER_FILES)))
    base = pathlib.Path(snapshot_download(tokenizer_from, allow_patterns=list(TOKENIZER_FILES)))
    verify_same_vocabulary(source / "tokenizer.json", base / "tokenizer.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        staged = pathlib.Path(work) / "model"
        staged.mkdir()
        for path in source.iterdir():
            if any(path.match(pattern) for pattern in WEIGHT_FILES):
                (staged / path.name).symlink_to(path)
        for name in TOKENIZER_FILES:
            if (base / name).exists():
                shutil.copy(base / name, staged / name)
        full = pathlib.Path(work) / "model-BF16.gguf"
        subprocess.run(
            [sys.executable, str(llama_cpp / "convert_hf_to_gguf.py"), str(staged), "--outtype", "bf16", "--no-mtp",
             "--outfile", str(full)],
            check=True,
        )  # fmt: skip
        subprocess.run([str(llama_cpp / "build/bin/llama-quantize"), str(full), str(out), quant], check=True)
    out.with_name(out.name + ".sha256").write_text(f"{_sha256(out)}  {out.name}\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Export an mference_assistant checkpoint to a quantized GGUF.")
    parser.add_argument("--model", required=True, help="Checkpoint directory, or a Hub id.")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="The quantized GGUF file to write.")
    parser.add_argument("--quant", default="Q4_K_M", help="llama-quantize type (default: %(default)s).")
    parser.add_argument(
        "--tokenizer-from",
        default="Qwen/Qwen3.5-4B",
        help="Hub id whose tokenizer files the converter reads (default: %(default)s).",
    )
    parser.add_argument(
        "--llama-cpp", type=pathlib.Path, required=True, help="llama.cpp checkout with build/bin/llama-quantize."
    )
    args = parser.parse_args()
    print(export(args.model, args.tokenizer_from, args.out, args.quant, args.llama_cpp))


if __name__ == "__main__":
    main()
