#!/usr/bin/env python
"""The GGUF export: it refuses a checkpoint whose vocabulary differs from the tokenizer it borrows, hands the converter
the checkpoint's weights with the base model's tokenizer files and no MTP head, quantizes to the requested type, and
writes the file's sha256 beside it."""

import hashlib
import json
import pathlib
import stat
import sys

import pytest

from scripts.environments.mference_assistant import export_gguf

_CONVERTER = """import json, pathlib, sys
staged = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[sys.argv.index("--outfile") + 1])
record = {"argv": sys.argv[2:], "files": sorted(p.name for p in staged.iterdir()),
          "tokenizer_config": (staged / "tokenizer_config.json").read_text()}
pathlib.Path(sys.argv[0]).with_name("converted.json").write_text(json.dumps(record))
out.write_bytes(b"BF16:" + (staged / "model.safetensors").read_bytes())
"""
_QUANTIZER = """#!{python}
import pathlib, sys
source, target, quant = sys.argv[1:4]
pathlib.Path(target).write_bytes(quant.encode() + b":" + pathlib.Path(source).read_bytes())
"""


def _tokenizer(added: list[str], vocab: dict | None = None) -> dict:
    return {
        "model": {"vocab": vocab or {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]},
        "added_tokens": [{"id": 3 + index, "content": content} for index, content in enumerate(added)],
    }


def _write(directory: pathlib.Path, files: dict[str, str | bytes]) -> pathlib.Path:
    directory.mkdir(parents=True)
    for name, content in files.items():
        path = directory / name
        path.write_bytes(content) if isinstance(content, bytes) else path.write_text(content)
    return directory


@pytest.fixture
def llama_cpp(tmp_path):
    root = _write(tmp_path / "llama.cpp", {"convert_hf_to_gguf.py": _CONVERTER})
    quantizer = root / "build/bin/llama-quantize"
    quantizer.parent.mkdir(parents=True)
    quantizer.write_text(_QUANTIZER.format(python=sys.executable))
    quantizer.chmod(quantizer.stat().st_mode | stat.S_IXUSR)
    return root


@pytest.fixture
def base(tmp_path, monkeypatch):
    directory = _write(
        tmp_path / "base",
        {
            "tokenizer.json": json.dumps(_tokenizer(["<|im_start|>", "<|im_end|>"])),
            "tokenizer_config.json": '{"from": "base"}',
            "chat_template.jinja": "{{ messages }}",
        },
    )
    monkeypatch.setattr(export_gguf, "snapshot_download", lambda repo_id, allow_patterns: str(directory))
    return directory


def _checkpoint(tmp_path, tokenizer: dict) -> pathlib.Path:
    return _write(
        tmp_path / "checkpoint-75",
        {
            "model.safetensors": b"weights",
            "config.json": "{}",
            "tokenizer.json": json.dumps(tokenizer),
            "tokenizer_config.json": '{"from": "checkpoint"}',
            "trainer_state.json": "{}",
        },
    )


def test_export_converts_the_weights_with_the_base_tokenizer_and_writes_its_sha256(tmp_path, llama_cpp, base):
    # transformers 5 appends unused audio tokens past the base model's added tokens: the same vocabulary.
    checkpoint = _checkpoint(tmp_path, _tokenizer(["<|im_start|>", "<|im_end|>", "<|audio_pad|>"]))
    out = tmp_path / "runs/run/gguf/run-Q4_K_M.gguf"
    assert export_gguf.export(str(checkpoint), "Qwen/Qwen3.5-4B", out, "Q4_K_M", llama_cpp) == out
    assert out.read_bytes() == b"Q4_K_M:BF16:weights"
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    assert out.with_name("run-Q4_K_M.gguf.sha256").read_text() == f"{digest}  run-Q4_K_M.gguf\n"
    converted = json.loads((llama_cpp / "converted.json").read_text())
    assert converted["argv"][:3] == ["--outtype", "bf16", "--no-mtp"]
    assert converted["tokenizer_config"] == '{"from": "base"}', "the converter reads the base model's tokenizer files"
    assert "trainer_state.json" not in converted["files"] and "model.safetensors" in converted["files"]


@pytest.mark.parametrize(
    ("tokenizer", "message"),
    [
        (_tokenizer(["<|im_start|>", "<|im_end|>"], vocab={"a": 0, "b": 1, "ba": 2}), "another vocabulary"),
        (_tokenizer(["<|im_start|>"]), "lacks 1 added tokens"),
    ],
)
def test_export_refuses_a_checkpoint_whose_vocabulary_differs(tmp_path, llama_cpp, base, tokenizer, message):
    checkpoint = _checkpoint(tmp_path, tokenizer)
    out = tmp_path / "run-Q4_K_M.gguf"
    with pytest.raises(ValueError, match=message):
        export_gguf.export(str(checkpoint), "Qwen/Qwen3.5-4B", out, "Q4_K_M", llama_cpp)
    assert not out.exists() and not (llama_cpp / "converted.json").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
