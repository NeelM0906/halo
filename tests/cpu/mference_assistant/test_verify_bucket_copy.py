#!/usr/bin/env python
"""The bucket copy check: a listing that matches the directory passes, and a missing file, a resized file and a
leftover ``.tmp`` copy beside the weights each fail by name."""

import json
import subprocess
import sys

import pytest

from scripts.environments.mference_assistant.verify_bucket_copy import bucket_copy_differences
from tests.common.repo import REPO_ROOT

PREFIX = "run/grpo/checkpoint-45"


def _checkpoint(tmp_path):
    local = tmp_path / "checkpoint-45"
    (local / "sub").mkdir(parents=True)
    (local / "model.safetensors").write_bytes(b"w" * 64)
    (local / "sub" / "config.json").write_text("{}")
    return local


def _listing(files: dict[str, int]) -> list[dict]:
    return [{"type": "file", "path": f"{PREFIX}/{name}", "size": size} for name, size in files.items()]


def test_a_matching_listing_passes(tmp_path):
    local = _checkpoint(tmp_path)
    assert bucket_copy_differences(local, _listing({"model.safetensors": 64, "sub/config.json": 2}), PREFIX) == []


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({"sub/config.json": 2}, ["missing model.safetensors"]),
        ({"model.safetensors": 32, "sub/config.json": 2}, ["size of model.safetensors: 32 in the bucket, 64 on disk"]),
        ({"model.safetensors": 64, ".tmpab12": 64, "sub/config.json": 2}, ["extra .tmpab12"]),
    ],
)
def test_each_difference_is_named(tmp_path, files, expected):
    assert bucket_copy_differences(_checkpoint(tmp_path), _listing(files), PREFIX) == expected


def test_the_script_exits_non_zero_on_a_difference(tmp_path):
    local = _checkpoint(tmp_path)
    listing = tmp_path / "listing.json"
    script = REPO_ROOT / "scripts/environments/mference_assistant/verify_bucket_copy.py"
    listing.write_text(json.dumps(_listing({"sub/config.json": 2})))
    failed = subprocess.run([sys.executable, script, local, listing, PREFIX], capture_output=True, text=True)
    assert failed.returncode != 0 and "missing model.safetensors" in failed.stderr
    listing.write_text(json.dumps(_listing({"model.safetensors": 64, "sub/config.json": 2})))
    passed = subprocess.run([sys.executable, script, local, listing, PREFIX], capture_output=True, text=True)
    assert passed.returncode == 0, passed.stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
