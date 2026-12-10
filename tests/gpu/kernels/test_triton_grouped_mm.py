#!/usr/bin/env python
"""The SM90 Triton grouped GEMMs behind ``grouped_mm`` at Inkling-2-Mini's expert projections, the short-receive kernel
and the persistent TMA one: forward and input gradient against an fp64 per-expert loop and against ``F.grouped_mm``,
ragged and empty groups, a width off the tile, CUDA-graph replay over new offsets, and the shapes they decline going to
``F.grouped_mm`` bit for bit."""

import os
from unittest import mock

import torch
import torch.nn.functional as F

from halo.kernels import grouped_mm as grouped_mm_module
from halo.kernels.grouped_mm import grouped_mm
from tests.common.harness import gpu_test_main, record_check, skip_unless_hopper
from tests.common.rank_log import log

DEV = "cuda"
EXPERTS, TOP_K, HIDDEN, INTERMEDIATE = 128, 8, 2304, 1152


class _TritonLaunches:
    """Counts one Triton path's launches, so a check cannot pass on ``F.grouped_mm`` alone."""

    def __init__(self, path: str = "_triton_grouped_mm"):
        self.count = 0
        self.path = path
        self.original = getattr(grouped_mm_module, path)

    def __enter__(self):
        def counted(*args):
            self.count += 1
            return self.original(*args)

        setattr(grouped_mm_module, self.path, counted)
        return self

    def __exit__(self, *exc):
        setattr(grouped_mm_module, self.path, self.original)


def _offsets(tokens: int, seed: int, empty: tuple[int, ...] = (3, 77, 127)) -> torch.Tensor:
    """Group ends of ``tokens`` routed top-k by a skewed popularity, with some experts routed nothing."""
    generator = torch.Generator().manual_seed(seed)
    popularity = torch.distributions.Dirichlet(torch.full((EXPERTS,), 0.7)).sample()
    popularity[list(empty)] = 0
    picks = torch.multinomial(popularity.expand(tokens, -1), TOP_K, generator=generator)
    counts = torch.bincount(picks.flatten(), minlength=EXPERTS)
    return counts.cumsum(0).to(torch.int32).to(DEV)


def _loop_fp64(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    out, start = [], 0
    for group, end in enumerate(offs.tolist()):
        out.append(a[start:end].double() @ b[group].double())
        start = end
    return torch.cat(out)


def _rel(x: torch.Tensor, ref: torch.Tensor) -> float:
    return ((x.double() - ref).norm() / ref.norm()).item()


def _projection(k: int, n: int, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randn(EXPERTS, k, n, device=DEV, dtype=torch.bfloat16) * k**-0.5


def _check_against_fp64(name: str, got: torch.Tensor, a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> None:
    reference = _loop_fp64(a, b, offs)
    cutlass = F.grouped_mm(a, b, offs=offs)
    got_err, cutlass_err = _rel(got, reference), _rel(cutlass, reference)
    log(f"    {name}: triton {got_err:.2e}, F.grouped_mm {cutlass_err:.2e} vs fp64")
    # Both round one fp32 accumulation to bf16; a dropped tile or a misplaced group is O(1).
    assert got_err <= 1.25 * cutlass_err + 1e-4, f"{name}: {got_err:.2e} against F.grouped_mm's {cutlass_err:.2e}"


def _check_projections(tokens: int, path: str, seed: int) -> None:
    """``gate_up`` (N 2304) and ``down`` (N 2304) forward, and both input gradients, ``down``'s 1152 wide: 4.5 of the
    256-wide tiles, so its last column tile is masked."""
    offs = _offsets(tokens, seed=seed)
    rows = int(offs[-1])
    for name, k, n in (("gate_up", HIDDEN, 2 * INTERMEDIATE), ("down", INTERMEDIATE, HIDDEN)):
        weight = _projection(k, n, seed=seed + 1)
        a = torch.randn(rows, k, device=DEV, dtype=torch.bfloat16).requires_grad_(True)
        grad = torch.randn(rows, n, device=DEV, dtype=torch.bfloat16)
        with _TritonLaunches(path) as launches:
            out = grouped_mm(a, weight, offs=offs)
            out.backward(grad)
        assert launches.count == 2, f"{name}: {launches.count} {path} launches, expected the forward and dX"
        _check_against_fp64(f"{name} forward ({rows} rows)", out, a.detach(), weight, offs)
        _check_against_fp64(f"{name} dX ({rows} rows)", a.grad, grad, weight.transpose(1, 2), offs)


def test_forward_and_input_gradients_match_fp64():
    _check_projections(1024, "_triton_grouped_mm", seed=0)


def test_tma_forward_and_input_gradients_match_fp64():
    """Past the short receives, at 32k rows, the persistent kernel serves both directions."""
    _check_projections(4096, "_tma_grouped_mm", seed=20)


def test_tma_takes_only_input_gradients_past_the_forward_cap():
    """Past ``_TMA_MAX_FORWARD_ROWS`` the forward is ``F.grouped_mm``'s bit for bit and the input gradient the TMA
    kernel's, still matching fp64."""
    offs = _offsets(grouped_mm_module._TMA_MAX_FORWARD_ROWS // TOP_K + 64, seed=21)
    rows = int(offs[-1])
    assert rows > grouped_mm_module._TMA_MAX_FORWARD_ROWS
    weight = _projection(INTERMEDIATE, HIDDEN, seed=22)
    a = torch.randn(rows, INTERMEDIATE, device=DEV, dtype=torch.bfloat16).requires_grad_(True)
    grad = torch.randn(rows, HIDDEN, device=DEV, dtype=torch.bfloat16)
    with _TritonLaunches("_tma_grouped_mm") as launches:
        out = grouped_mm(a, weight, offs=offs)
        assert launches.count == 0 and torch.equal(out, F.grouped_mm(a.detach(), weight, offs=offs)), "forward"
        out.backward(grad)
    assert launches.count == 1, f"{launches.count} TMA launches, expected the input gradient alone"
    _check_against_fp64("down dX past the forward cap", a.grad, grad, weight.transpose(1, 2), offs)


def test_trainable_weights_keep_their_gradient_on_torch():
    """The weight gradient is ragged along its contraction, which the kernel does not serve."""
    offs = _offsets(512, seed=2)
    rows = int(offs[-1])
    weight = _projection(HIDDEN, 2 * INTERMEDIATE, seed=3).requires_grad_(True)
    a = torch.randn(rows, HIDDEN, device=DEV, dtype=torch.bfloat16)
    grad = torch.randn(rows, 2 * INTERMEDIATE, device=DEV, dtype=torch.bfloat16)
    grouped_mm(a, weight, offs=offs).backward(grad)
    expected = F.grouped_mm(a.t(), grad, offs=offs)
    assert torch.equal(weight.grad, expected), "the weight gradient left F.grouped_mm"


def test_graph_replay_follows_new_offsets():
    """The launches read the offsets on the device only: a captured forward of either kernel replayed over another
    routing of as many rows matches an eager call over that routing."""
    for tokens in (1024, 4096):
        _check_graph_replay(tokens)


def _check_graph_replay(tokens: int) -> None:
    weight = _projection(HIDDEN, 2 * INTERMEDIATE, seed=4)
    first, second = _offsets(tokens, seed=5), _offsets(tokens, seed=6)
    assert int(first[-1]) == int(second[-1]) and not torch.equal(first, second)
    a = torch.randn(int(first[-1]), HIDDEN, device=DEV, dtype=torch.bfloat16)
    offs = first.clone()
    grouped_mm(a, weight, offs=offs)  # compile outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = grouped_mm(a, weight, offs=offs)
    offs.copy_(second)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, grouped_mm(a, weight, offs=second)), f"{tokens} tokens: replay kept the routing"


def test_declined_shapes_run_torch_bit_for_bit():
    """Past the forward cap, at a narrow width, off bf16, on a weight in neither TMA layout or with the knob off, the
    call is ``F.grouped_mm``'s."""
    weight = _projection(HIDDEN, 2 * INTERMEDIATE, seed=7)
    long_offs = _offsets(grouped_mm_module._TMA_MAX_FORWARD_ROWS // TOP_K + 64, seed=8)
    long_a = torch.randn(int(long_offs[-1]), HIDDEN, device=DEV, dtype=torch.bfloat16)
    mid_offs = _offsets(4096, seed=12)
    mid_a = torch.randn(int(mid_offs[-1]), HIDDEN, device=DEV, dtype=torch.bfloat16)
    # Every other expert of a stack: neither the weight nor its transpose is contiguous.
    strided = torch.randn(2 * EXPERTS, HIDDEN, 2 * INTERMEDIATE, device=DEV, dtype=torch.bfloat16)[::2]
    narrow = _projection(HIDDEN, 16, seed=9)
    offs = _offsets(256, seed=10)
    a = torch.randn(int(offs[-1]), HIDDEN, device=DEV, dtype=torch.bfloat16)
    cases = {
        "past_the_forward_cap": (long_a, weight, long_offs),
        "strided_weight": (mid_a, strided, mid_offs),
        "narrow_output": (a, narrow, offs),
        "fp32": (a.float(), weight.float(), offs),
    }
    with _TritonLaunches() as launches, _TritonLaunches("_tma_grouped_mm") as tma_launches:
        for name, (x, w, o) in cases.items():
            assert torch.equal(grouped_mm(x, w, offs=o), F.grouped_mm(x, w, offs=o)), name
        with mock.patch.dict(os.environ, {"HALO_TRITON_GROUPED_MM": "0"}):
            assert torch.equal(grouped_mm(a, weight, offs=offs), F.grouped_mm(a, weight, offs=offs)), "knob off"
            assert torch.equal(grouped_mm(mid_a, weight, offs=mid_offs), F.grouped_mm(mid_a, weight, offs=mid_offs))
    assert launches.count + tma_launches.count == 0, "a declined call launched a Triton kernel"
    with _TritonLaunches() as launches:
        grouped_mm(a, weight, offs=offs)
    assert launches.count == 1, "the served control call did not launch the Triton kernel"


def test_zero_rows():
    weight = _projection(HIDDEN, 2 * INTERMEDIATE, seed=11)
    a = torch.empty(0, HIDDEN, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    offs = torch.zeros(EXPERTS, device=DEV, dtype=torch.int32)
    with _TritonLaunches() as launches:
        out = grouped_mm(a, weight, offs=offs)
        out.sum().backward()
    assert launches.count == 2 and out.shape == (0, 2 * INTERMEDIATE) and a.grad.shape == a.shape


@gpu_test_main(exact_world_size=1, prefix="triton_grouped_mm", partial_state=False)
def run(ctx) -> dict:
    skip_unless_hopper("the Triton grouped GEMM")
    log(f"Triton grouped GEMM tests on {torch.cuda.get_device_name()}")
    checks: dict[str, bool] = {}
    record_check(checks, "forward_and_input_gradients_match_fp64", test_forward_and_input_gradients_match_fp64)
    record_check(
        checks, "tma_forward_and_input_gradients_match_fp64", test_tma_forward_and_input_gradients_match_fp64
    )
    record_check(
        checks,
        "tma_takes_only_input_gradients_past_the_forward_cap",
        test_tma_takes_only_input_gradients_past_the_forward_cap,
    )
    record_check(
        checks, "trainable_weights_keep_their_gradient_on_torch", test_trainable_weights_keep_their_gradient_on_torch
    )
    record_check(checks, "graph_replay_follows_new_offsets", test_graph_replay_follows_new_offsets)
    record_check(checks, "declined_shapes_run_torch_bit_for_bit", test_declined_shapes_run_torch_bit_for_bit)
    record_check(checks, "zero_rows", test_zero_rows)
    return {"checks": checks}


if __name__ == "__main__":
    run()
