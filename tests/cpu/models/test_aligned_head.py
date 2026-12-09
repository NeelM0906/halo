"""The aligned output head: which heads take it, and its split GEMMs' forward and gradients against ``F.linear`` in
fp64, run on CPU through the autograd function the CUDA path calls."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from halo.models.aligned_head import AlignedHeadLinear, _AlignedHeadLinear, apply_aligned_output_head


class _Model(nn.Module):
    def __init__(self, head: nn.Module):
        super().__init__()
        self.head = head

    def get_output_embeddings(self) -> nn.Module:
        return self.head


class _LinearSubclass(nn.Linear):
    pass


@pytest.mark.parametrize(
    ("head", "applies"),
    [
        (nn.Linear(16, 1003, bias=False), True),
        (nn.Linear(16, 1000, bias=False), False),
        (nn.Linear(16, 1003, bias=True), False),
        (nn.Linear(16, 5, bias=False), False),
        (_LinearSubclass(16, 1003, bias=False), False),
        (nn.Embedding(1003, 16), False),
    ],
    ids=["odd_width", "multiple_of_8", "bias", "narrower_than_8", "subclass", "not_linear"],
)
def test_only_a_plain_bias_free_head_off_a_multiple_of_8_is_aligned(head, applies):
    model = _Model(head)
    original = type(head)
    assert apply_aligned_output_head(model) is applies
    assert type(head) is (AlignedHeadLinear if applies else original)
    # Idempotent: a second pass leaves the swapped head as it is.
    assert apply_aligned_output_head(model) is False
    assert type(head) is (AlignedHeadLinear if applies else original)


def test_a_model_without_an_output_head_is_left_alone():
    assert apply_aligned_output_head(nn.Linear(4, 9, bias=False)) is False


def test_the_swap_keeps_parameters_and_state_dict_keys():
    head = nn.Linear(16, 1003, bias=False)
    weight = head.weight
    model = _Model(head)
    keys = list(model.state_dict())
    apply_aligned_output_head(model)
    assert list(model.state_dict()) == keys and model.head.weight is weight


def test_a_cpu_call_runs_nn_linear():
    torch.manual_seed(0)
    head = nn.Linear(16, 1003, bias=False)
    hidden = torch.randn(2, 5, 16)
    expected = head(hidden)
    apply_aligned_output_head(_Model(head))
    got = head(hidden)
    assert torch.equal(got, expected) and got.is_contiguous()


@pytest.mark.parametrize("width", [9, 1003, 1007])
def test_split_gemms_match_f_linear_with_gradients(width):
    """The rows past the last multiple of 8 (1, 3 and 7 of them) reach the logits and both gradients."""
    torch.manual_seed(width)
    hidden = torch.randn(3, 7, 16, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(width, 16, dtype=torch.float64, requires_grad=True)
    ref_hidden = hidden.detach().clone().requires_grad_(True)
    ref_weight = weight.detach().clone().requires_grad_(True)
    grad = torch.randn(3, 7, width, dtype=torch.float64)

    logits = _AlignedHeadLinear.apply(hidden, weight)
    expected = F.linear(ref_hidden, ref_weight)
    torch.testing.assert_close(logits, expected, rtol=1e-12, atol=1e-12)
    assert logits.stride(-2) % 8 == 0 and logits.stride(-2) > width, logits.stride()

    logits.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(hidden.grad, ref_hidden.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(weight.grad, ref_weight.grad, rtol=1e-12, atol=1e-12)


def test_a_frozen_weight_gets_no_gradient_and_keeps_no_input():
    hidden = torch.randn(4, 16, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(1003, 16, dtype=torch.float64)
    logits = _AlignedHeadLinear.apply(hidden, weight)
    assert logits.grad_fn.saved_tensors[0] is None
    logits.sum().backward()
    torch.testing.assert_close(hidden.grad, weight.sum(0).expand(4, -1), rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
