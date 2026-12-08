"""Muse Glimmer's decoder on fused kernels, behind ``HALO_MUSE_GLIMMER_KERNELS``: each of a layer's four ``(1 + w)``
sandwich norms and its weightless q/k norm as one Triton row kernel (``grouped_rms_norm``), its rotary embedding of q
and k as one launch, and its MLP's SiLU and product as one GLU kernel, in place of transformers' eager chains of
elementwise ops. The saved upstream forwards are the reference and the fallback, so the knob off, or a call the
kernels cannot take, runs upstream's arithmetic."""

from __future__ import annotations

import functools

import torch
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.kernels.gated_residual import grouped_rms_norm
from halo.kernels.rotary_embedding import rotary_embedding, warm_rotary_embedding_kernels
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_FORWARD_ATTR = "_halo_muse_glimmer_kernels"
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def uses_muse_glimmer_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_MUSE_GLIMMER_KERNELS", True)


def _is_fusable(x: torch.Tensor, *params: torch.Tensor) -> bool:
    """CUDA, a non-empty input in a supported dtype that any active autocast keeps, and plain (unsharded) parameters."""
    if not (uses_muse_glimmer_kernels() and x.is_cuda and x.numel() and x.dtype in _SUPPORTED_DTYPES):
        return False
    if torch.is_autocast_enabled("cuda") and x.dtype != torch.get_autocast_dtype("cuda"):
        return False
    # A DTensor parameter is a subclass of Tensor: a sharded weight the row kernel cannot read whole.
    return all(type(p) in (torch.Tensor, nn.Parameter) for p in params)


@functools.cache
def _unit_scale(width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """The zero offset under which ``grouped_rms_norm``'s ``(1 + w)`` scale is the identity."""
    return torch.zeros(width, device=device, dtype=dtype)


def _weightless_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps)`` over the last dim in fp32, stored in ``x``'s dtype and layout: the rows are read
    in memory order, so the transposed ``[batch, heads, positions, head_dim]`` projections need no copy."""
    order = [*sorted(range(x.dim() - 1), key=x.stride, reverse=True), x.dim() - 1]
    dense = x.permute(order).contiguous()
    width = x.shape[-1]
    out = grouped_rms_norm(dense.view(-1, width), _unit_scale(width, x.device, x.dtype), eps, 1)
    return out.view(dense.shape).permute([order.index(d) for d in range(x.dim())])


def _rms_norm_forward(original):
    @functools.wraps(original)
    def forward(self, hidden_states):
        if self.with_scale or not _is_fusable(hidden_states):
            return original(self, hidden_states)
        return _weightless_rms_norm(hidden_states, self.eps)

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def _rotary_forward(original):
    @functools.wraps(original)
    def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
        # The kernel rounds to the inputs' dtype, where eager promotes a product with a wider table.
        if unsqueeze_dim != 1 or not _is_fusable(q) or not q.dtype == k.dtype == cos.dtype == sin.dtype:
            return original(q, k, cos, sin, unsqueeze_dim)
        return rotary_embedding(q, k, cos, sin)

    setattr(apply_rotary_pos_emb, _FORWARD_ATTR, True)
    return apply_rotary_pos_emb


def _centered_norm_forward(original):
    @functools.wraps(original)
    def forward(self, x):
        if not _is_fusable(x, self.weight):
            return original(self, x)
        width = x.shape[-1]
        return grouped_rms_norm(x.reshape(-1, width), self.weight, self.eps, 1).view(x.shape)

    setattr(forward, _FORWARD_ATTR, True)
    return forward


@functools.cache
def _glu_combine(act_fn: nn.Module) -> GluCombine | None:
    """The fused combine for one layer's activation, probed once per instance."""
    return resolve_fused_glu_mul(act_fn)


def _mlp_forward(original):
    @functools.wraps(original)
    def forward(self, x):
        combine = _glu_combine(self.act_fn)
        if combine is None or not _is_fusable(x):
            return original(self, x)
        return self.down_proj(combine(self.gate_proj(x), self.up_proj(x)))

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def muse_glimmer_kernel_layouts(model: nn.Module) -> set[tuple]:
    """``(device, dtype, sandwich-norm weight dtype, hidden size, norm eps, MLP width, GLU combine, query heads, key
    heads, head dim, q/k norm eps)`` of each decoder layer of ``model``."""
    layouts = set()
    for module in model.modules():
        if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer):
            gate = module.mlp.gate_proj
            weight = getattr(gate, "base_layer", gate).weight
            attention = module.self_attn
            for norm in (module.input_layernorm, module.post_attention_layernorm):
                layouts.add(
                    (
                        weight.device, weight.dtype, norm.weight.dtype, norm.weight.numel(), norm.eps,
                        weight.shape[0], _glu_combine(module.mlp.act_fn), attention.config.num_attention_heads,
                        attention.config.num_key_value_heads, attention.head_dim, attention.qk_norm.eps,
                    )
                )  # fmt: skip
    return layouts


def warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Compile the norm, rotary and GLU kernels each CUDA decoder layer of ``model`` runs, forward and backward, so no
    step compiles one. Rank-local, no collective; a no-op with the knob off."""
    if not uses_muse_glimmer_kernels() or not torch.cuda.is_available():
        return
    for layout in sorted(muse_glimmer_kernel_layouts(model), key=str):
        device, dtype, norm_dtype, hidden, eps, width, combine, q_heads, k_heads, head_dim, qk_eps = layout
        if device.type != "cuda" or dtype not in _SUPPORTED_DTYPES:
            continue
        options = {"device": device, "requires_grad": True}
        x = torch.zeros(1, hidden, dtype=dtype, **options)
        weight = torch.zeros(hidden, dtype=norm_dtype, **options)
        normed = grouped_rms_norm(x, weight, eps, 1)
        torch.autograd.grad(normed, (x, weight), torch.ones_like(normed))
        heads = torch.zeros(1, 1, q_heads, head_dim, dtype=dtype, **options).transpose(1, 2)
        normed = _weightless_rms_norm(heads, qk_eps)
        torch.autograd.grad(normed, heads, torch.ones_like(normed))
        warm_rotary_embedding_kernels(device, dtype, dtype, q_heads, k_heads, head_dim)
        if combine is not None:
            gate, up = (torch.zeros(1, width, dtype=dtype, **options) for _ in range(2))
            mixed = combine(gate, up)
            torch.autograd.grad(mixed, (gate, up), torch.ones_like(mixed))


def apply_muse_glimmer_patches() -> None:
    """Idempotent. Replace the decoder's norm, rotary and MLP forwards with kernel forwards that fall back to
    upstream's; a moved upstream signature raises."""
    norm_cls = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    rms_norm_cls = modeling_muse_glimmer.MuseGlimmerRMSNorm
    mlp_cls = modeling_muse_glimmer.MuseGlimmerTextMLP
    rotary = modeling_muse_glimmer.apply_rotary_pos_emb
    if not getattr(norm_cls.forward, _FORWARD_ATTR, False):
        verify_upstream_parameters(norm_cls.forward, ("self", "x"), "apply_muse_glimmer_patches")
        patch_layer_forward(norm_cls, _centered_norm_forward(norm_cls.forward))
    if not getattr(mlp_cls.forward, _FORWARD_ATTR, False):
        verify_upstream_parameters(mlp_cls.forward, ("self", "x"), "apply_muse_glimmer_patches")
        patch_layer_forward(mlp_cls, _mlp_forward(mlp_cls.forward))
    if not getattr(rms_norm_cls.forward, _FORWARD_ATTR, False):
        verify_upstream_parameters(rms_norm_cls.forward, ("self", "hidden_states"), "apply_muse_glimmer_patches")
        patch_layer_forward(rms_norm_cls, _rms_norm_forward(rms_norm_cls.forward))
    if not getattr(rotary, _FORWARD_ATTR, False):
        verify_upstream_parameters(rotary, ("q", "k", "cos", "sin", "unsqueeze_dim"), "apply_muse_glimmer_patches")
        modeling_muse_glimmer.apply_rotary_pos_emb = _rotary_forward(rotary)
    register_kernel_warmup(warm_muse_glimmer_kernels)
