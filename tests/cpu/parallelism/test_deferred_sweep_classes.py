#!/usr/bin/env python3
"""The deferred sweep's parameter classes are built once per model and read ``requires_grad`` every step: a stale
class set would sync a frozen parameter or skip a trainable one, and the expert divide would miss its experts. The
top-level unwrap is memoized per ``self.model`` object, held by reference."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.parallelism.ep_layers import EPLayersMixin
from halo.trainers.parallelism.grad_sync import GradientSyncMixin
from tests.common.ep_stubs import StubEPLayerBase

E, H, M = 2, 4, 8
_MIXIN_MOD = "halo.trainers.parallelism.grad_sync"
_EP_CFG = SimpleNamespace(is_deferred_dp=False, ep_group_size=2)


class _StubEPLayer(StubEPLayerBase):
    def __init__(self):
        super().__init__()
        self.ep_config = SimpleNamespace(
            fsdp_shard_ep1_experts=False,
            ep_group_size=2,
            experts_fsdp_managed=False,
            sweep_reduces_across_replicas=False,
        )
        self.gate = nn.Linear(H, E, bias=False)
        self.gate_proj = nn.Parameter(torch.randn(E, H, M))
        self.down_proj = nn.Parameter(torch.randn(E, M, H))


def _model() -> nn.Module:
    return nn.Sequential(nn.Linear(H, H), _StubEPLayer(), nn.Linear(H, H))


class _StubTrainer(EPLayersMixin, GradientSyncMixin):
    def __init__(self):
        self.model = _model()
        self._param_id_caches = {}

    def _top_level_model(self) -> nn.Module:
        return self.model


def _fresh_walk(trainer: _StubTrainer) -> tuple[list, list, list]:
    """The classes as one uncached pass over the trainable parameters computes them."""
    expert_ids = trainer._get_sharded_expert_param_ids()
    expert, world = [], []
    for _name, param in trainer.model.named_parameters():
        if param.requires_grad:
            (expert if id(param) in expert_ids else world).append(param)
    return expert, world, []


def _same(got, want) -> bool:
    return all(
        len(g) == len(w) and all(a is b for a, b in zip(g, w, strict=True)) for g, w in zip(got, want, strict=True)
    )


def test_cached_classes_match_a_fresh_walk_without_walking_again():
    trainer = _StubTrainer()
    first = trainer._classify_deferred_params(_EP_CFG)
    assert _same(first, _fresh_walk(trainer))
    assert [id(p) for p in first[0]] == [id(trainer.model[1].gate_proj), id(trainer.model[1].down_proj)]

    def refuse(*args, **kwargs):
        raise AssertionError("the classes were rebuilt on a cached step")

    with patch.object(trainer.model, "named_parameters", refuse):
        second = trainer._classify_deferred_params(_EP_CFG)
    assert _same(second, first)


def test_a_requires_grad_flip_shows_on_the_next_call():
    trainer = _StubTrainer()
    trainer._classify_deferred_params(_EP_CFG)
    frozen = (trainer.model[0].weight, trainer.model[1].down_proj)
    for param in frozen:
        param.requires_grad_(False)
    expert, world, _ = trainer._classify_deferred_params(_EP_CFG)
    assert not {id(p) for p in frozen} & {id(p) for p in expert + world}
    assert _same((expert, world, []), _fresh_walk(trainer))
    for param in frozen:
        param.requires_grad_(True)
    assert _same(trainer._classify_deferred_params(_EP_CFG), _fresh_walk(trainer))


def test_the_wrap_and_a_new_model_rebuild_the_classes():
    trainer = _StubTrainer()
    stale = trainer._classify_deferred_params(_EP_CFG)
    displaced = []  # held so CPython cannot recycle the freed ids
    for module in trainer.model.modules():
        for name, param in list(module.named_parameters(recurse=False)):
            displaced.append(param)
            setattr(module, name, nn.Parameter(param.detach().clone()))
    trainer._param_id_caches.clear()  # as the wrap clears the store
    rebuilt = trainer._classify_deferred_params(_EP_CFG)
    assert _same(rebuilt, _fresh_walk(trainer))
    assert not {id(p) for group in rebuilt for p in group} & {id(p) for group in stale for p in group}

    trainer.model = _model()  # a new object, with no clear: the PP split or accelerate's prepare
    assert _same(trainer._classify_deferred_params(_EP_CFG), _fresh_walk(trainer))


class _FakeDTensor:
    def __init__(self, ndim: int, size: int):
        self.device_mesh = SimpleNamespace(ndim=ndim, size=lambda: size, shape=(size,) * ndim)


def test_a_misplaced_shard_raises_only_while_trainable():
    """The mesh refusal still follows ``requires_grad`` per call, as the uncached walk applied it."""
    shard = SimpleNamespace(requires_grad=False, data=_FakeDTensor(2, 2))
    model = SimpleNamespace(named_parameters=lambda: [("layers.0.attn.weight", shard)])
    host = SimpleNamespace(
        _param_id_caches={},
        _top_level_model=lambda: model,
        _get_sharded_expert_param_ids=lambda: set(),
        _get_ep_param_ids=lambda: set(),
    )
    host._build_deferred_classes = lambda m, cfg: GradientSyncMixin._build_deferred_classes(host, m, cfg)
    ep_cfg = SimpleNamespace(is_deferred_dp=True, ep_group_size=2)
    with patch(f"{_MIXIN_MOD}.DTensor", _FakeDTensor):
        assert GradientSyncMixin._classify_deferred_params(host, ep_cfg) == ([], [], [])
        shard.requires_grad = True
        with pytest.raises(RuntimeError, match="must not set is_deferred_dp"):
            GradientSyncMixin._classify_deferred_params(host, ep_cfg)


def test_the_top_level_model_is_unwrapped_once_per_model_object():
    calls = []

    def unwrap(model):
        calls.append(model)
        return model

    host = SimpleNamespace(model=nn.Linear(H, H))
    with patch("halo.trainers.distributed_trainer.unwrap_framework_wrappers", unwrap):
        first = DistributedTrainerMixin._top_level_model(host)
        assert DistributedTrainerMixin._top_level_model(host) is first
        assert len(calls) == 1
        host.model = nn.Linear(H, H)
        assert DistributedTrainerMixin._top_level_model(host) is host.model
        assert len(calls) == 2
    # Held by reference, so a freed model cannot alias the next one through a recycled id.
    assert host._top_level_model_of[0] is host.model


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
