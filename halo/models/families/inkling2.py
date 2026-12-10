"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals, message gates and per-head
query, key, value and relative-logit norms on fused kernels, which the load warms."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.attention_residual import attention_residual, warm_attention_residual_kernels
from halo.kernels.grouped_mm import warm_grouped_mm_kernels
from halo.kernels.head_norm import head_l2_clip, head_rms_norm, warm_head_norm_kernels
from halo.kernels.message_gate import message_gate_inputs, message_gate_mix, warm_message_gate_kernels
from halo.kernels.short_convolution import short_convolution, warm_short_convolution_kernels
from halo.kernels.sigmoid_gate import sigmoid_gate, warm_sigmoid_gate_kernels
from halo.kernels.softcap import softcap, warm_softcap_kernels
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, build_relative_logits
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.layer_graphs import run_graphed_layer
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward
UPSTREAM_MESSAGE_GATE_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageGate.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
# The padding mask in the dtype the convolution kernel reads, kept on the forward's mask.
_KERNEL_MASK_ATTR = "_inkling2_convolution_mask"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, softmax over the blocks (:func:`attention_residual`): on
    CUDA one kernel pair holding only its inputs and a few scalars a position for the backward. Upstream's attention
    interface runs the eager attention for this family, whose backward holds the stacked fp32 states and scores."""
    queries = self.query.view(-1, partial_block_states.shape[-1])
    return attention_residual(block_states, partial_block_states, queries, self.norm.eps).unbind(-2)


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``, its norms and mix fused around the three
    projections. Each projection runs through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on
    input at its weight's dtype: fp32 where the run keeps upstream's pin (fp32 masters), the run dtype where it casts
    it, which upstream's fp32 input would not meet."""
    gate_inputs = message_gate_inputs(hidden_states, message, self.norm.eps, self.down_proj.weight.dtype)
    gate_hidden_states = self.down_proj(gate_inputs)
    forget = self.forget_gate_proj(gate_hidden_states.to(self.forget_gate_proj.weight.dtype))
    gain = self.message_gate_proj(gate_hidden_states.to(self.message_gate_proj.weight.dtype))
    return message_gate_mix(hidden_states, message, forget, gain)


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    return attention_residual(block_states, partial_block_states, self.query[loop_layer_idx], self.norm.eps)


def _l2_clip_forward(upstream):
    """On CUDA, :func:`head_l2_clip`: one kernel pair for upstream's chain of casts, norm, clamp and product."""

    @functools.wraps(upstream)
    def forward(self, hidden_states):
        if not hidden_states.is_cuda:
            return upstream(self, hidden_states)
        return head_l2_clip(hidden_states, self.threshold)

    return forward


def _scaled_l2_clip_forward(upstream):
    """On CUDA, :func:`head_l2_clip` after the learned per-head scale."""

    @functools.wraps(upstream)
    def forward(self, hidden_states, position_ids=None):
        if not hidden_states.is_cuda:
            return upstream(self, hidden_states, position_ids)
        return head_l2_clip(hidden_states, self.threshold, self.scale)

    return forward


def _log_scaled_l2_clip_forward(upstream):
    """On CUDA, :func:`head_l2_clip` after the learned per-head scale and before the per-token log scale, whose
    factors the module's own ``log_scale`` computes from ``position_ids``."""

    @functools.wraps(upstream)
    def forward(self, hidden_states, position_ids):
        if not hidden_states.is_cuda:
            return upstream(self, hidden_states, position_ids)
        ones = torch.ones(*position_ids.shape, 1, 1, device=position_ids.device)
        token_scale = self.log_scale(ones, position_ids)[..., 0, 0]
        return head_l2_clip(hidden_states, self.l2_clip.threshold, self.scale, token_scale)

    return forward


def _unweighted_rms_norm_forward(upstream):
    """On CUDA, :func:`head_rms_norm`: one kernel pair over each vector of the last dimension."""

    @functools.wraps(upstream)
    def forward(self, hidden_states):
        if not hidden_states.is_cuda:
            return upstream(self, hidden_states)
        return head_rms_norm(hidden_states, self.eps)

    return forward


def _gated_output_projection_forward(upstream):
    """On CUDA, the gate as one :func:`sigmoid_gate` kernel pair between the two projections."""

    @functools.wraps(upstream)
    def forward(self, attn_output, hidden_states):
        if not attn_output.is_cuda:
            return upstream(self, attn_output, hidden_states)
        return self.linear(sigmoid_gate(attn_output, self.gate_proj(hidden_states)))

    return forward


def _softcap_forward(upstream):
    """On CUDA, :func:`softcap`: one kernel each way where upstream's divide, tanh and scale make three."""

    @functools.wraps(upstream)
    def forward(self, hidden_states):
        if not hidden_states.is_cuda:
            return upstream(self, hidden_states)
        return softcap(hidden_states, self.softcap)

    return forward


@functools.cache
def _distance_stand_in(q_len: int, device: torch.device) -> torch.Tensor:
    """One per length, so a graphed layer call reads the same tensor at every step."""
    return torch.zeros((), dtype=torch.long, device=device).expand(q_len, q_len)


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        return _distance_stand_in(inputs_embeds.shape[1], inputs_embeds.device)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the logits :func:`build_relative_logits` emits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_kernel_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        return build_relative_logits(relative_states, self.proj)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits skip the dense bias, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer.
    Where :func:`run_graphed_layer` can, the call replays from CUDA graphs."""

    def eager(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_kernel_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        return run_graphed_layer(self, eager, args, kwargs)

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _kernel_positions(convolution, hidden_states: torch.Tensor) -> torch.Tensor | None:
    """The one-row ``position_ids`` the convolution kernel stops each tap at, or None for rows of one document each;
    refuses what :func:`_layer_crossing_taps` refuses."""
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return None
    if positions.shape[0] != 1 or hidden_states.shape[0] != 1:
        _layer_crossing_taps(convolution, hidden_states)
        return None
    return positions


def _kernel_mask(conv_mask: torch.Tensor | None) -> torch.Tensor | None:
    if conv_mask is None:
        return None
    mask = getattr(conv_mask, _KERNEL_MASK_ATTR, None)
    if mask is None:
        mask = conv_mask.to(torch.int32).contiguous()
        setattr(conv_mask, _KERNEL_MASK_ATTR, mask)
    return mask


def _runs_convolution_kernel(hidden_states: torch.Tensor, cache, kwargs: dict) -> bool:
    return hidden_states.is_cuda and cache is None and kwargs.get("seq_idx") is None


def _short_convolution_forward(upstream):
    """On CUDA without a cache, :func:`short_convolution`. Otherwise, on a packed row, the upstream convolution less
    the taps that reach into the previous document; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if _runs_convolution_kernel(hidden_states, cache, kwargs):
            # conv1d's taps run oldest first; the kernel's row ``lag`` weights the token ``lag`` back.
            weight = self.conv1d.weight.squeeze(1).flip(-1).t().contiguous()
            positions = _kernel_positions(self, hidden_states)
            divisor = math.sqrt(self.conv_kernel_size + 1)
            return short_convolution(hidden_states, weight, None, positions, _kernel_mask(conv_mask), divisor)
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On CUDA without a cache, :func:`short_convolution`. Otherwise, on a packed row, the upstream convolution with
    each tap's weight zeroed where it reaches into the previous document; a row holding one document runs the upstream
    forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if _runs_convolution_kernel(hidden_states, cache, kwargs):
            batch_size, seq_len, _ = hidden_states.shape
            dynamic = self.weight_proj(dynamic_input).float()
            dynamic = dynamic.view(batch_size, seq_len, self.num_heads, self.conv_kernel_size)
            positions = _kernel_positions(self, hidden_states)
            divisor = math.sqrt(2 * self.conv_kernel_size + 1)
            return short_convolution(
                hidden_states, self.static_weight, dynamic, positions, _kernel_mask(conv_mask), divisor
            )
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
        "l2_clip": cls("L2Clip").forward,
        "scaled_l2_clip": cls("ScaledL2Clip").forward,
        "log_scaled_l2_clip": cls("LogScaledL2Clip").forward,
        "unweighted_rms_norm": cls("UnweightedRMSNorm").forward,
        "gated_output_projection": cls("GatedOutputProjection").forward,
        "softcap": cls("Softcap").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(upstream["l2_clip"], ("self", "hidden_states"), "_l2_clip_forward")
    verify_upstream_parameters(
        upstream["scaled_l2_clip"], ("self", "hidden_states", "position_ids"), "_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        upstream["log_scaled_l2_clip"], ("self", "hidden_states", "position_ids"), "_log_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        upstream["unweighted_rms_norm"], ("self", "hidden_states"), "_unweighted_rms_norm_forward"
    )
    verify_upstream_parameters(
        upstream["gated_output_projection"],
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    verify_upstream_parameters(upstream["softcap"], ("self", "hidden_states"), "_softcap_forward")
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    patch_layer_forward(cls("L2Clip"), _l2_clip_forward(upstream["l2_clip"]))
    patch_layer_forward(cls("ScaledL2Clip"), _scaled_l2_clip_forward(upstream["scaled_l2_clip"]))
    patch_layer_forward(cls("LogScaledL2Clip"), _log_scaled_l2_clip_forward(upstream["log_scaled_l2_clip"]))
    patch_layer_forward(cls("UnweightedRMSNorm"), _unweighted_rms_norm_forward(upstream["unweighted_rms_norm"]))
    patch_layer_forward(
        cls("GatedOutputProjection"), _gated_output_projection_forward(upstream["gated_output_projection"])
    )
    patch_layer_forward(cls("Softcap"), _softcap_forward(upstream["softcap"]))
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


_ATTENTION_RESIDUALS = (
    inkling2_modeling.Inkling2BlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual,
)
_TEXT_MODELS = (inkling2_modeling.Inkling2TextModel, inkling2_loop_modeling.Inkling2LoopTextModel)
_KEY_VALUE_PROJECTIONS = (
    inkling2_modeling.Inkling2KeyValueProjection,
    inkling2_loop_modeling.Inkling2LoopKeyValueProjection,
)
_L2_CLIPS = (inkling2_modeling.Inkling2L2Clip, inkling2_loop_modeling.Inkling2LoopL2Clip)
_SCALED_L2_CLIPS = (
    inkling2_modeling.Inkling2ScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopScaledL2Clip,
    inkling2_modeling.Inkling2LogScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip,
)
_LOG_SCALED_L2_CLIPS = (inkling2_modeling.Inkling2LogScaledL2Clip, inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip)


def _head_norm_layouts(text_model: nn.Module, dtype: torch.dtype) -> set[tuple]:
    """``(device, head_dim, warm-up options)`` of each head norm ``text_model`` runs: the key clip and value norm of
    every key/value projection, and every scaled clip (queries, relative logits) with and without its scale's
    gradient, since a PEFT wrap freezes it after the load."""
    layouts = set()
    for module in text_model.modules():
        if isinstance(module, _KEY_VALUE_PROJECTIONS):
            clip = isinstance(module.norm, _L2_CLIPS)
            layouts.add((module.linear.weight.device, module.head_dim, (("clip", clip),)))
        elif isinstance(module, _SCALED_L2_CLIPS):
            for scale_grad in (True, False):
                options = (
                    ("scale_dtype", module.scale.dtype),
                    ("scale_grad", scale_grad),
                    ("token_scale", isinstance(module, _LOG_SCALED_L2_CLIPS)),
                )
                layouts.add((module.scale.device, module.scale.shape[-1], options))
    return layouts


_GATED_OUTPUT_PROJECTIONS = (
    inkling2_modeling.Inkling2GatedOutputProjection,
    inkling2_loop_modeling.Inkling2LoopGatedOutputProjection,
)
_SHORT_CONVOLUTIONS = (inkling2_modeling.Inkling2ShortConvolution, inkling2_loop_modeling.Inkling2LoopShortConvolution)
# The stacked ``[experts, K, N]`` projections an expert layer runs through ``grouped_mm``.
_EXPERT_WEIGHTS = ("gate_up_proj", "down_proj")
_DYNAMIC_SHORT_CONVOLUTIONS = (
    inkling2_modeling.Inkling2DynamicShortConvolution,
    inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
)


def _convolution_layouts(text_model: nn.Module) -> set[tuple]:
    """``(device, taps dtype, channels, kernel size, heads or None)`` of each short convolution ``text_model`` runs."""
    layouts = set()
    for module in text_model.modules():
        if isinstance(module, _SHORT_CONVOLUTIONS):
            weight = module.conv1d.weight
            layouts.add((weight.device, weight.dtype, weight.shape[0], module.conv_kernel_size, None))
        elif isinstance(module, _DYNAMIC_SHORT_CONVOLUTIONS):
            weight = module.static_weight
            layouts.add((weight.device, weight.dtype, weight.shape[1], module.conv_kernel_size, module.num_heads))
    return layouts


def warm_inkling2_kernels(model: nn.Module) -> None:
    """Compile the attention-residual, message-gate, head-norm, short-convolution, output-gate and expert grouped-GEMM
    kernels each CUDA text model of ``model`` runs, at its dtypes: the finished blocks and the projections' outputs at
    the embedding's dtype, the partial block at it or in fp32. Rank-local, no collective."""
    for text_model in model.modules():
        if not isinstance(text_model, _TEXT_MODELS) or not text_model.embed_tokens.weight.is_cuda:
            continue
        config = text_model.config
        block_dtype = text_model.embed_tokens.weight.dtype
        partial_dtypes = tuple(dict.fromkeys((block_dtype, torch.float32)))
        max_blocks = math.ceil(config.num_hidden_layers / config.n_layers_per_attn_res_block)
        residuals = {
            (module.query.device, module.query.dtype, 1 if module.query.dim() == 1 else module.query.shape[-2])
            for module in text_model.modules()
            if isinstance(module, _ATTENTION_RESIDUALS)
        }
        for device, query_dtype, num_queries in sorted(residuals, key=str):
            warm_attention_residual_kernels(
                device, block_dtype, partial_dtypes, query_dtype, config.hidden_size, num_queries, max_blocks
            )
        gates = {
            (gate.down_proj.weight.device, gate.down_proj.weight.dtype, projection.weight.dtype, gate.norm.eps)
            for gate in text_model.modules()
            if isinstance(gate, inkling2_loop_modeling.Inkling2LoopMessageGate)
            for projection in (gate.forget_gate_proj, gate.message_gate_proj)
        }
        for device, input_dtype, gate_dtype, eps in sorted(gates, key=str):
            warm_message_gate_kernels(device, input_dtype, gate_dtype, config.hidden_size, eps)
        for device, head_dim, options in sorted(_head_norm_layouts(text_model, block_dtype), key=str):
            warm_head_norm_kernels(device, block_dtype, head_dim, **dict(options))
        # A convolution takes its states in the block dtype or, off an fp32 residual, in fp32.
        for device, weight_dtype, channels, kernel, heads in sorted(_convolution_layouts(text_model), key=str):
            for states_dtype in partial_dtypes:
                warm_short_convolution_kernels(device, states_dtype, weight_dtype, channels, kernel, heads)
        output_gates = {
            (module.gate_proj.weight.device, module.gate_proj.weight.dtype)
            for module in text_model.modules()
            if isinstance(module, _GATED_OUTPUT_PROJECTIONS)
        }
        for device, logits_dtype in sorted(output_gates, key=str):
            warm_sigmoid_gate_kernels(device, block_dtype, logits_dtype)
        # The logits and the expert activation's softcaps both run on fp32.
        warm_softcap_kernels(text_model.embed_tokens.weight.device, torch.float32)
        expert_weights = {
            (weight.shape, weight.dtype, weight.device, weight.stride()): weight
            for module in text_model.modules()
            for name in _EXPERT_WEIGHTS
            if isinstance(weight := getattr(module, name, None), torch.Tensor) and weight.dim() == 3 and weight.is_cuda
        }
        for weight in expert_weights.values():
            warm_grouped_mm_kernels(weight)


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once, and their kernels' load-time warm-up."""
    register_kernel_warmup(warm_inkling2_kernels)
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
