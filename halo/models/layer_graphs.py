"""CUDA graphs of a gradient-checkpointed layer's calls on one process. A reentrant checkpoint runs a layer's forward
under ``no_grad``, then later its recompute and backward back to back, so each call signature's forward and backward
are captured once, into one memory pool every layer shares, and replayed in place of the layer's eager kernels: a
launch-bound step pays a few copies and one replay per pass instead of each kernel's host cost."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn.modules import module as module_hooks

from halo.env import env_flag, env_int
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

# ``HALO_LAYER_GRAPHS=0`` runs every opted-in layer eagerly.
_LAYER_GRAPHS_ENABLED = env_flag("HALO_LAYER_GRAPHS", True)
# Past this many tokens a call runs eagerly: its kernels hide their launches, and the pool would hold a larger call's
# activations beside the eager allocator's.
_MAX_TOKENS = env_int("HALO_LAYER_GRAPH_MAX_TOKENS", 8192)
# Where a layer keeps its captures, by call signature.
_CAPTURES_ATTR = "_halo_layer_graphs"

# Per device, the pool every capture shares. The static tensors the graphs read and write, by role, shape and dtype:
# calls replay one at a time, so the captures of one role and shape share a buffer.
_pools: dict[torch.device, tuple[int, int]] = {}
_buffers: dict[tuple, torch.Tensor] = {}
_announced: set[type] = set()


def _buffer(role: tuple, like: torch.Tensor) -> torch.Tensor:
    key = (role, tuple(like.shape), like.dtype, like.device)
    buffer = _buffers.get(key)
    if buffer is None:
        buffer = _buffers[key] = torch.empty(like.shape, dtype=like.dtype, device=like.device)
    return buffer


def _pool(device: torch.device) -> tuple[int, int]:
    pool = _pools.get(device)
    if pool is None:
        with torch.cuda.device(device):
            pool = _pools[device] = torch.cuda.graph_pool_handle()
    return pool


def _is_held(tensor: torch.Tensor) -> bool:
    """An expanded tensor (a zero stride over more than one element) is read in place: it takes no copy, so a call
    passing another one is another signature."""
    return any(stride == 0 and size > 1 for stride, size in zip(tensor.stride(), tensor.shape, strict=True))


def _named_values(args: tuple, kwargs: dict) -> Iterator[tuple[int | str, object]]:
    """The call's values in signature order: positional, then keyword by name."""
    yield from enumerate(args)
    yield from sorted(kwargs.items())


def _signature(args: tuple, kwargs: dict) -> tuple[tuple, tuple[torch.Tensor, ...]] | None:
    """The call's capture key and the tensors it copies in, in signature order; None when a value is a
    non-contiguous tensor or unhashable."""
    key, copied = [], []
    for name, value in _named_values(args, kwargs):
        if isinstance(value, torch.Tensor):
            if _is_held(value):
                key.append((name, "held", value.shape, value.stride(), value.dtype, value.data_ptr()))
            elif value.is_contiguous():
                key.append((name, "copied", value.shape, value.dtype, value.device, value.requires_grad))
                copied.append(value)
            else:
                return None
            continue
        try:
            hash(value)
        except TypeError:
            return None
        key.append((name, value))
    return tuple(key), tuple(copied)


def _with_copied(args: tuple, kwargs: dict, replacements: list[torch.Tensor]) -> tuple[tuple, dict]:
    """``args`` and ``kwargs`` with their copied tensors replaced, in signature order."""
    values = iter(replacements)

    def swap(value):
        return next(values) if isinstance(value, torch.Tensor) and not _is_held(value) else value

    new_args = tuple(swap(value) for value in args)
    new_kwargs = {name: swap(value) for name, value in sorted(kwargs.items())}
    return new_args, new_kwargs


def _graph_mode(layer: nn.Module, args: tuple) -> str | None:
    """``forward`` in a reentrant checkpoint's first pass, ``recompute`` in its recompute, None to run eagerly."""
    if not _LAYER_GRAPHS_ENABLED or not layer.training:
        return None
    scope = active_recompute_scope()
    if scope is None or not scope.grad_enabled:
        return None
    first = args[0] if args else None
    if not isinstance(first, torch.Tensor) or not first.is_cuda or first.shape[:-1].numel() > _MAX_TOKENS:
        return None
    if module_hooks._global_forward_hooks or module_hooks._global_forward_pre_hooks or get_global_world_size() > 1:
        return None
    grad_enabled = torch.is_grad_enabled()
    if not grad_enabled and not scope.is_recompute:
        return "forward"
    if grad_enabled and scope.is_recompute:
        return "recompute"
    return None


def _verify_capturable(layer: nn.Module, params: tuple[nn.Parameter, ...]) -> None:
    """A replay runs no Python: a submodule's hook, a parameter's gradient hook or a live dropout would run at the
    capture alone."""
    remedy = "Set HALO_LAYER_GRAPHS=0 to run the layer eagerly."
    for name, module in layer.named_modules():
        if name and (module._forward_hooks or module._forward_pre_hooks or module._backward_hooks):
            raise RuntimeError(f"{type(layer).__name__}.{name} carries a module hook a graph replay skips. {remedy}")
        if isinstance(module, nn.Dropout) and module.p > 0:
            raise RuntimeError(
                f"{type(layer).__name__}.{name} drops out at p={module.p}, which a graph replay draws unlike its "
                f"checkpoint recompute. {remedy}"
            )
    for param in params:
        if param._backward_hooks or param._post_accumulate_grad_hooks:
            raise RuntimeError(
                f"A trainable parameter of {type(layer).__name__} carries a gradient hook a graph replay skips. {remedy}"
            )


@dataclass
class _Capture:
    """One call signature's forward and backward graphs and the static tensors they read and write."""

    forward: torch.cuda.CUDAGraph
    backward: torch.cuda.CUDAGraph
    inputs: tuple[torch.Tensor, ...]
    output: torch.Tensor
    grad_output: torch.Tensor
    input_grads: tuple[torch.Tensor | None, ...]
    params: tuple[nn.Parameter, ...]
    param_grads: tuple[torch.Tensor | None, ...]

    def load(self, copied: tuple[torch.Tensor, ...]) -> None:
        for static, value in zip(self.inputs, copied, strict=True):
            static.copy_(value)

    def accumulate_param_grads(self) -> None:
        """Into each parameter's ``.grad``, as the eager backward's accumulation would."""
        summed, added = [], []
        for param, grad in zip(self.params, self.param_grads, strict=True):
            if grad is None:
                continue
            if param.grad is None:
                param.grad = grad.clone()
            else:
                summed.append(param.grad)
                added.append(grad)
        if summed:
            torch._foreach_add_(summed, added)


def _capture(layer: nn.Module, forward: Callable, args: tuple, kwargs: dict, copied: tuple[torch.Tensor, ...]):
    """Warm the call eagerly on a side stream, then capture its forward, which copies its output to a static buffer,
    and its backward, which copies the input and parameter gradients to static buffers, back to back into the shared
    pool: once both are taken their activations are free for the next capture."""
    device = args[0].device
    params = tuple(param for param in layer.parameters() if param.requires_grad)
    _verify_capturable(layer, params)
    inputs = tuple(_buffer(("input", index), value) for index, value in enumerate(copied))
    for static, value in zip(inputs, copied, strict=True):
        static.copy_(value)

    def call_on_static():
        # Fresh aliases per pass, so a cache a module keeps on an input tensor is built inside the pass.
        aliases = [
            static.detach().requires_grad_(value.requires_grad) for static, value in zip(inputs, copied, strict=True)
        ]
        call_args, call_kwargs = _with_copied(args, kwargs, aliases)
        return forward(layer, *call_args, **call_kwargs), [alias for alias in aliases if alias.requires_grad]

    current = torch.cuda.current_stream(device)
    side = torch.cuda.Stream(device)
    side.wait_stream(current)
    with torch.cuda.stream(side), torch.enable_grad():
        out, targets = call_on_static()
        if not isinstance(out, torch.Tensor) or not out.requires_grad:
            raise RuntimeError(
                f"{type(layer).__name__} returned {type(out).__name__} without a gradient, where a graphed layer call "
                "returns one tensor that takes one. Set HALO_LAYER_GRAPHS=0 to run the layer eagerly."
            )
        warm_grads = torch.autograd.grad(out, [*targets, *params], torch.zeros_like(out), allow_unused=True)
    current.wait_stream(side)
    output, grad_output = _buffer(("output",), out), _buffer(("grad_output",), out)
    grad_buffers = [
        None if grad is None else _buffer(("grad", role) if role < len(targets) else ("param", id(owner)), grad)
        for role, (grad, owner) in enumerate(zip(warm_grads, [*targets, *params], strict=True))
    ]
    del out, targets, warm_grads

    pool = _pool(device)
    forward_graph, backward_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    try:
        with torch.enable_grad(), torch.cuda.graph(forward_graph, pool=pool, capture_error_mode="thread_local"):
            out, targets = call_on_static()
            output.copy_(out)
        with torch.cuda.graph(backward_graph, pool=pool, capture_error_mode="thread_local"):
            grads = torch.autograd.grad(out, [*targets, *params], grad_output, allow_unused=True)
            for buffer, grad in zip(grad_buffers, grads, strict=True):
                if (buffer is None) != (grad is None):
                    raise RuntimeError("the captured backward reached other inputs than its eager warm-up")
                if grad is not None:
                    buffer.copy_(grad)
    except RuntimeError as error:
        raise RuntimeError(
            f"Capturing a CUDA graph of {type(layer).__name__} failed: {error}. A graphed layer call may not "
            "synchronize with the host. Set HALO_LAYER_GRAPHS=0 to run it eagerly."
        ) from error
    input_grads = iter(grad_buffers[: len(targets)])
    if type(layer) not in _announced:
        _announced.add(type(layer))
        logger.info(
            f"Replaying {type(layer).__name__} calls from CUDA graphs (HALO_LAYER_GRAPHS=0 runs them eagerly)."
        )
    return _Capture(
        forward=forward_graph,
        backward=backward_graph,
        inputs=inputs,
        output=output,
        grad_output=grad_output,
        input_grads=tuple(next(input_grads) if value.requires_grad else None for value in copied),
        params=params,
        param_grads=tuple(grad_buffers[len(targets) :]),
    )


class _GraphedCall(torch.autograd.Function):
    """A recompute's replay: the forward graph now, the backward graph when its gradient arrives, which a reentrant
    checkpoint asks for before any other call replays."""

    @staticmethod
    def forward(ctx, capture: _Capture, *copied: torch.Tensor) -> torch.Tensor:
        capture.load(copied)
        capture.forward.replay()
        ctx.capture = capture
        return capture.output.detach()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        capture = ctx.capture
        capture.grad_output.copy_(grad_output)
        capture.backward.replay()
        capture.accumulate_param_grads()
        return None, *(None if grad is None else grad.clone() for grad in capture.input_grads)


def run_graphed_layer(layer: nn.Module, forward: Callable, args: tuple, kwargs: dict):
    """``forward(layer, *args, **kwargs)``. On one CUDA process, training inside a reentrant checkpoint, at most
    ``HALO_LAYER_GRAPH_MAX_TOKENS`` tokens a call: replayed from its call signature's CUDA graphs, captured at the
    signature's first call. ``forward`` returns one tensor, synchronizes nothing with the host and reads every tensor
    that changes between calls through ``args`` and ``kwargs``; a capture raises otherwise."""
    mode = _graph_mode(layer, args)
    signature = _signature(args, kwargs) if mode is not None else None
    if signature is None:
        return forward(layer, *args, **kwargs)
    key, copied = signature
    captures = layer.__dict__.setdefault(_CAPTURES_ATTR, {})
    capture = captures.get(key)
    if capture is None:
        if mode == "recompute":
            return forward(layer, *args, **kwargs)
        capture = captures[key] = _capture(layer, forward, args, kwargs, copied)
    if mode == "forward":
        capture.load(copied)
        capture.forward.replay()
        return capture.output.clone()
    return _GraphedCall.apply(capture, *copied)
