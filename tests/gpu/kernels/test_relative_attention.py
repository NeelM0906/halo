#!/usr/bin/env python
"""The relative-attention kernel (``halo/kernels/relative_attention.py``): its bf16 output and the gradients of the
query, key, value, relative states, projection and sinks are no further from an fp64 eager attention than the same
eager attention in bf16 is, on one call at Inkling-2-Mini's head shape (full and sliding, 2,048 tokens past the 1,024
extent, with the key/value gradients split per query head and not, and on query, key and value sliced out of one fused
projection) and on a batch of two short rows, one of three packed documents under a sliding window and one left-padded,
at a small extent whose tiles straddle it; its backward is bitwise repeatable; and at 4,096 tokens it runs forward and
backward faster than ``inkling2_relative_flex``'s FlexAttention call."""

import contextlib
import time

import torch

from halo.kernels import relative_attention as attention_kernel
from halo.kernels.relative_attention import relative_attention, warm_relative_attention_kernels
from halo.models.attention.inkling2_relative_flex import (
    _compiled_flex,
    _first_keys,
    _relative_score_mod,
    _row_block_masks,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
MINI = {"heads": 24, "kv_heads": 8, "head_dim": 128, "d_rel": 16, "extent": 1024}


def _eager(query, key, value, states, projection, sinks, first, valid) -> torch.Tensor:
    """Dense attention with the relative bias ``states @ projection`` gathered per distance, the sink as an extra logit
    of value zero. Returns ``[batch, length, heads, head_dim]``."""
    batch, heads, length, head_dim = query.shape
    extent = projection.shape[-1]
    relative = (states @ projection).transpose(1, 2)
    group = heads // key.shape[1]
    key, value = key.repeat_interleave(group, 1), value.repeat_interleave(group, 1)
    positions = torch.arange(length, device=query.device)
    distance = positions[:, None] - positions[None, :]
    index = distance.clamp(0, extent - 1)[None, None].expand(batch, heads, -1, -1)
    bias = relative.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
    scores = query @ key.transpose(-1, -2) * head_dim**-0.5 + bias
    reach = (distance >= 0)[None] & (positions[None, None, :] >= first[:, :, None].long())
    if valid is not None:
        reach = reach & valid[:, None, :].bool()
    scores = scores.masked_fill(~reach[:, None], float("-inf"))
    probabilities = torch.cat([scores, sinks], dim=-1).float().softmax(-1).to(query.dtype)[..., :-1]
    return (probabilities @ value).transpose(1, 2)


def _kernel(query, key, value, states, projection, sinks, first, valid) -> torch.Tensor:
    return relative_attention(query, key, value, states, projection, sinks, first, valid, query.shape[-1] ** -0.5)


def _inputs(batch, heads, kv_heads, head_dim, d_rel, extent, length, seed):
    generator = torch.Generator(device=DEV).manual_seed(seed)
    shapes = {
        # The layers hand the kernel transposed views of [batch, length, heads, head_dim].
        "query": (batch, length, heads, head_dim),
        "key": (batch, length, kv_heads, head_dim),
        "value": (batch, length, kv_heads, head_dim),
        "states": (batch, length, heads, d_rel),
        "projection": (d_rel, extent),
        "sinks": (batch, length, heads),
    }
    inputs = {
        name: torch.randn(*shape, device=DEV, dtype=torch.float64, generator=generator)
        for name, shape in shapes.items()
    }
    inputs["projection"] *= d_rel**-0.5
    return inputs


def _as_call(inputs: dict, dtype: torch.dtype, fused: bool = False) -> tuple[dict, dict]:
    """Fused, query, key and value are slices of one ``[batch, length, heads + 2 * kv_heads, head_dim]`` tensor, as a
    fused projection hands them over: views whose gradients cannot share their strides."""
    leaves = {name: tensor.to(dtype).detach().requires_grad_() for name, tensor in inputs.items()}
    call = {name: leaves[name].transpose(1, 2) for name in ("query", "key", "value", "sinks")}
    if fused:
        names = ("query", "key", "value")
        packed = torch.cat([leaves[name] for name in names], dim=2)
        slices = packed.split([leaves[name].shape[2] for name in names], dim=2)
        call.update({name: piece.transpose(1, 2) for name, piece in zip(names, slices, strict=True)})
    call["sinks"] = call["sinks"].unsqueeze(-1)
    return leaves, {**call, "states": leaves["states"], "projection": leaves["projection"]}


def _output_and_gradients(attention, inputs, dtype, first, valid, rows, fused=False) -> dict[str, torch.Tensor]:
    leaves, call = _as_call(inputs, dtype, fused)
    out = attention(**call, first=first, valid=valid)
    (out.double().square() * rows[:, :, None, None]).mean().backward()
    return {
        "output": (out.detach().double() * rows[:, :, None, None]),
        **{n: t.grad.double() for n, t in leaves.items()},
    }


def _check_against_fp64(
    batch, heads, kv_heads, head_dim, d_rel, extent, length, first, valid, seed, fused=False
) -> None:
    inputs = _inputs(batch, heads, kv_heads, head_dim, d_rel, extent, length, seed)
    # A padded query's output is never read; its row is left out of the loss.
    rows = torch.ones(batch, length, device=DEV, dtype=torch.float64) if valid is None else valid.double()
    reference = _output_and_gradients(_eager, inputs, torch.float64, first, valid, rows)
    assert all(torch.isfinite(t).all() for t in reference.values()), "premise: a finite reference"
    errors = {}
    for label, attention in (("eager", _eager), ("kernel", _kernel)):
        got = _output_and_gradients(attention, inputs, torch.bfloat16, first, valid, rows, fused)
        errors[label] = {n: ((got[n] - reference[n]).norm() / reference[n].norm()).item() for n in reference}
    for name in reference:
        log(f"    bf16 vs fp64, {name}: eager {errors['eager'][name]:.2e}, kernel {errors['kernel'][name]:.2e}")
    for name in reference:
        assert errors["kernel"][name] <= 1.25 * errors["eager"][name] + 1e-4, (
            f"the kernel's {name} is further from fp64 than eager bf16's: {errors['kernel'][name]:.2e} against "
            f"{errors['eager'][name]:.2e}"
        )


@contextlib.contextmanager
def _key_value_split(split: bool):
    """Every key/value-gradient grid splits per query head, or none does."""
    waves = attention_kernel._KEY_VALUE_SPLIT_WAVES
    attention_kernel._KEY_VALUE_SPLIT_WAVES = 10**9 if split else 0
    try:
        yield
    finally:
        attention_kernel._KEY_VALUE_SPLIT_WAVES = waves


def check_mini_shape(window: int | None, split: bool, fused: bool = False) -> None:
    length = 2048
    positions = torch.arange(length, device=DEV).unsqueeze(0)
    first = _first_keys(positions, window, 1, length).contiguous()
    group, tiles = MINI["heads"] // MINI["kv_heads"], length // attention_kernel._CONFIGS.key_value_grads.keys
    with _key_value_split(split):
        members = attention_kernel._key_value_members(1, MINI["kv_heads"], group, tiles, torch.device(DEV))
        assert members == (1 if split else group), f"premise: the key/value grid covers {members} heads a program"
        _check_against_fp64(1, **MINI, length=length, first=first, valid=None, seed=1, fused=fused)


def check_packed_and_padded_rows() -> None:
    """Extent 48, ``d_rel`` 4 and length 300: tiles of 32 to 128 queries straddle the extent. Row 0 packs documents of
    140, 90 and 70 tokens under a 64-token window; row 1 is one document whose first 37 tokens are padding."""
    length, extent = 300, 48
    row0 = torch.cat([torch.arange(n) for n in (140, 90, 70)])
    position_ids = torch.stack([row0, torch.arange(length)]).to(DEV)
    first = torch.cat(
        [_first_keys(position_ids[:1], 64, 1, length), _first_keys(position_ids[1:], None, 1, length)]
    ).contiguous()
    valid = torch.ones(2, length, device=DEV, dtype=torch.int32)
    valid[1, :37] = 0
    _check_against_fp64(2, 6, 2, 64, 4, extent, length, first, valid, seed=2)


def check_backward_repeatable() -> None:
    length = 1024
    inputs = _inputs(1, **MINI, length=length, seed=3)
    first = torch.zeros(1, length, device=DEV, dtype=torch.int32)
    rows = torch.ones(1, length, device=DEV, dtype=torch.float64)
    runs = [_output_and_gradients(_kernel, inputs, torch.bfloat16, first, None, rows) for _ in range(2)]
    for name in runs[0]:
        assert torch.equal(runs[0][name], runs[1][name]), f"{name} differs between two identical calls"


def _time(fn) -> float:
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / 5 * 1e3


def check_faster_than_flex() -> None:
    length = 4096
    inputs = _inputs(1, **MINI, length=length, seed=4)
    leaves, call = _as_call(inputs, torch.bfloat16)
    positions = torch.arange(length, device=DEV).unsqueeze(0)
    first = _first_keys(positions, None, 1, length).contiguous()
    block_mask = _row_block_masks(positions, None, None, 1, length)[0]

    def kernel():
        _kernel(**call, first=first, valid=None).float().square().mean().backward()

    def flex():
        query, key, value = (call[n].contiguous() for n in ("query", "key", "value"))
        relative = (call["states"] @ call["projection"]).transpose(1, 2)
        out = _compiled_flex(
            query, key, value, score_mod=_relative_score_mod(relative), block_mask=block_mask,
            scale=MINI["head_dim"] ** -0.5, enable_gqa=True,
        )  # fmt: skip
        out.float().square().mean().backward()

    times = {name: _time(fn) for name, fn in (("kernel", kernel), ("flex", flex))}
    log(f"  4,096 tokens, full layer, fwd+bwd: kernel {times['kernel']:.2f} ms, flex {times['flex']:.2f} ms")
    assert times["kernel"] < times["flex"], "the kernel is slower than FlexAttention"


@gpu_test_main(exact_world_size=1, prefix="relative_attention", partial_state=False)
def run(ctx) -> dict:
    warm_relative_attention_kernels(torch.device(DEV), torch.bfloat16, **MINI)
    checks: dict[str, bool] = {}
    record_check(checks, "mini_full_against_fp64", lambda: check_mini_shape(None, split=False))
    record_check(checks, "mini_full_split_against_fp64", lambda: check_mini_shape(None, split=True))
    record_check(checks, "mini_sliding_against_fp64", lambda: check_mini_shape(MINI["extent"], split=False))
    record_check(checks, "mini_sliding_split_against_fp64", lambda: check_mini_shape(MINI["extent"], split=True))
    for split in (False, True):
        record_check(
            checks,
            f"mini_fused_projection{'_split' if split else ''}_against_fp64",
            lambda split=split: check_mini_shape(None, split=split, fused=True),
        )
    record_check(checks, "packed_and_padded_rows_against_fp64", check_packed_and_padded_rows)
    record_check(checks, "backward_repeatable", check_backward_repeatable)
    record_check(checks, "faster_than_flex", check_faster_than_flex)
    return {"checks": checks}


if __name__ == "__main__":
    run()
