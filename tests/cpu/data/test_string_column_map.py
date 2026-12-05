#!/usr/bin/env python
"""A string-column map gives each worker one contiguous run of rows of about equal text bytes, and writes the rows,
order and cache name of the plain coordinated map."""

import numpy as np
import pytest
from datasets import Dataset, Features, List, Value, load_from_disk

from halo.data.pipeline import coordinated_map as coordination
from halo.data.pipeline.coordinated_map import (
    coordinated_map,
    coordinated_string_column_map,
    supports_string_column_map,
)
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR

FEATURES = Features({"lengths": List(Value("int32"))})

_WORKERS = 4


def _word_lengths(batch):
    """Drops an empty or missing text, as the raw-text map does, so the output has fewer rows than the input."""
    return {"lengths": [[len(word) for word in text.split()] for text in batch["text"] if text]}


def _in_memory_texts() -> Dataset:
    """Long texts first, then short ones, so equal row counts give the first worker most of the bytes."""
    texts = [" ".join(["word"] * (400 - i)) if i < 40 else f"short {i}" for i in range(120)]
    texts[3], texts[77] = "", None
    return Dataset.from_dict({"id": list(range(len(texts))), "text": texts})


def _texts(directory) -> Dataset:
    """The texts read from an Arrow file, with an indices mapping the map must read through."""
    _in_memory_texts().save_to_disk(str(directory))
    return load_from_disk(str(directory)).select([*range(5, 120), *range(5)])


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))


@pytest.mark.parametrize("num_proc", [1, _WORKERS])
def test_it_writes_the_plain_maps_rows_under_its_cache_name(monkeypatch, tmp_path, num_proc):
    dataset = _texts(tmp_path / "source")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "plain"))
    plain = coordinated_map(
        dataset,
        _word_lengths,
        desc="lengths",
        num_proc=num_proc,
        batched=True,
        features=FEATURES,
        remove_columns=dataset.column_names,
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "balanced"))
    balanced = coordinated_string_column_map(dataset, _word_lengths, "text", FEATURES, "lengths", num_proc)
    assert balanced.features == plain.features
    assert balanced.with_format("arrow")[:] == plain.with_format("arrow")[:]
    assert getattr(balanced, CACHE_KEY_ATTR) == getattr(plain, CACHE_KEY_ATTR)


@pytest.mark.parametrize("parts", [1, 3, _WORKERS])
def test_each_run_holds_about_equal_bytes(parts):
    byte_lengths = np.array([2000] * 40 + [9] * 80)
    ranges = coordination._balanced_row_ranges(byte_lengths, parts)
    starts, stops = ranges["start"], ranges["stop"]
    assert starts[0] == 0 and stops[-1] == len(byte_lengths)
    assert starts[1:] == stops[:-1], "the ranges must cover every row once, in order"
    runs = [byte_lengths[start:stop].sum() for start, stop in zip(starts, stops, strict=True)]
    share = byte_lengths.sum() / parts
    assert all(abs(run - share) < byte_lengths.max() for run in runs), (runs, share)
    by_rows = [chunk.sum() for chunk in np.array_split(byte_lengths, parts)]
    assert parts == 1 or max(by_rows) > 2 * max(runs), "equal row counts would have balanced this input already"


def test_a_long_run_is_cut_into_equal_counts_of_ranges(monkeypatch):
    """Each worker returns a range's output whole, so a range is capped; every run keeps the same range count, so the
    even split ``datasets`` makes of the ranges still hands each worker one run."""
    monkeypatch.setattr(coordination, "_MAX_RANGE_ROWS", 7)
    byte_lengths = np.array([50] * 10 + [1] * 40)
    ranges = coordination._balanced_row_ranges(byte_lengths, 2)
    assert len(ranges["start"]) % 2 == 0
    assert max(stop - start for start, stop in zip(ranges["start"], ranges["stop"], strict=True)) <= 7
    second_run = ranges["start"][len(ranges["start"]) // 2]
    assert second_run == 5, "the runs split where the first reaches half the bytes, at the long rows' sixth"


def test_it_maps_only_a_string_column_of_rows_read_from_files(tmp_path):
    """In-memory rows would be pickled whole into every worker, where the plain map sends each worker its share."""
    on_disk = _texts(tmp_path / "source")
    assert supports_string_column_map(on_disk, "text")
    assert not supports_string_column_map(on_disk, "id")
    assert not supports_string_column_map(_in_memory_texts(), "text")
    with pytest.raises(TypeError, match="no string column of rows read from Arrow files"):
        coordinated_string_column_map(_in_memory_texts(), _word_lengths, "text", FEATURES, "lengths", 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
