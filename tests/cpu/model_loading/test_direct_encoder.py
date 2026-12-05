#!/usr/bin/env python
"""The Rust tokenizer a raw-text map encodes with directly gives the ids of the transformers tokenizer's own call, and
any tokenizer whose call adds a step of its own keeps that call."""

import copy

import pytest
from multiprocess.reduction import ForkingPickler
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from halo.data.pipeline.text_rows import build_text_row_processor
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy, find_direct_encoder
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

TEXTS = [
    "A raw pretraining document.\n\nWith newlines and   runs of spaces.  ",
    "Ünïcodé — em—dashes… “quotes”, emoji 🚀🔥 and CJK 漢字かな",
    "Special tokens in plain text: <|im_end|> and <|endoftext|> stay what the call makes of them.",
    "def f(x):\n\treturn x * 2  # code\n",
    " ".join(["long"] * 3000),
]


@pytest.fixture(scope="module")
def tokenizer():
    return load_cached_tokenizer(QWEN3_0_6B)


def test_the_direct_encoder_gives_the_tokenizer_calls_ids(tokenizer):
    encoder = find_direct_encoder(tokenizer)
    assert encoder is tokenizer.backend_tokenizer, "Qwen3's tokenizer call runs straight into its Rust tokenizer"
    direct = [encoding.ids for encoding in encoder.encode_batch_fast(TEXTS, add_special_tokens=False)]
    assert direct == tokenizer(TEXTS, add_special_tokens=False, truncation=False)["input_ids"]


def _with_backend_truncation(tokenizer):
    tokenizer.backend_tokenizer.enable_truncation(max_length=8)


def _with_backend_padding(tokenizer):
    tokenizer.backend_tokenizer.enable_padding()


def _with_special_token_splitting(tokenizer):
    tokenizer.split_special_tokens = True


def _with_own_encode_path(tokenizer):
    class OwnEncodePath(type(tokenizer)):
        def _encode_plus(self, *args, **kwargs):
            return super()._encode_plus(*args, **kwargs)

    tokenizer.__class__ = OwnEncodePath


def _with_input_mode(tokenizer):
    class InputMode(type(tokenizer)):
        def _switch_to_input_mode(self):
            pass

    tokenizer.__class__ = InputMode


@pytest.mark.parametrize(
    "own_step",
    [
        _with_backend_truncation,
        _with_backend_padding,
        _with_special_token_splitting,
        _with_own_encode_path,
        _with_input_mode,
    ],
)
def test_a_call_with_a_step_of_its_own_keeps_the_call(tokenizer, own_step):
    """Each step changes what the call encodes, or resets the backend before encoding, so a direct encode could
    differ."""
    changed = copy.deepcopy(tokenizer)
    own_step(changed)
    assert find_direct_encoder(changed) is None


def test_the_gigatoken_proxy_keeps_its_own_call(tokenizer):
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_compat", None)
    assert isinstance(proxy, TokenizersBackend), "the proxy reports the wrapped type to isinstance"
    assert find_direct_encoder(proxy) is None


def test_the_text_map_ships_only_the_rust_tokenizer_to_its_workers(tokenizer):
    """A map pickles its callable into every worker; the transformers tokenizer would carry its vocabulary and merges
    as Python objects."""
    process_batch = build_text_row_processor(tokenizer, max_length=4096, truncate=False)
    captured = [cell.cell_contents for cell in process_batch.__closure__]
    assert tokenizer.backend_tokenizer in captured
    assert not any(isinstance(value, TokenizersBackend) for value in captured)
    unpickled = ForkingPickler.loads(ForkingPickler.dumps(process_batch))
    eos = tokenizer.eos_token_id
    expected = [tokenizer(text, add_special_tokens=False)["input_ids"] + [eos] for text in TEXTS]
    assert unpickled({"text": TEXTS})["input_ids"] == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
