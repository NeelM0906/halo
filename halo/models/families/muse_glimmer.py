"""Muse Glimmer's decoder on fused kernels, behind ``HALO_MUSE_GLIMMER_KERNELS``: each of a layer's four ``(1 + w)``
sandwich norms as one Triton row kernel (``grouped_rms_norm``) and its MLP's SiLU and product as one GLU kernel, in
place of transformers' eager chains of fp32 elementwise ops. The saved upstream forwards are the reference and the
fallback off CUDA, so the knob off, or a call the kernels cannot take, runs upstream's arithmetic."""

from __future__ import annotations

import functools

import torch
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.kernels.gated_residual import grouped_rms_norm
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
    """``(device, dtype, norm weight dtype, hidden size, norm eps, MLP width)`` of each decoder layer of ``model``."""
    layouts = set()
    for module in model.modules():
        if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer):
            gate = module.mlp.gate_proj
            weight = getattr(gate, "base_layer", gate).weight
            for norm in (module.input_layernorm, module.post_attention_layernorm):
                layouts.add(
                    (weight.device, weight.dtype, norm.weight.dtype, norm.weight.numel(), norm.eps, weight.shape[0])
                )
    return layouts


def warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Compile the norm and GLU kernels each CUDA decoder layer of ``model`` runs, forward and backward, so no step
    compiles one. Rank-local, no collective; a no-op with the knob off."""
    if not uses_muse_glimmer_kernels() or not torch.cuda.is_available():
        return
    combine = GluCombine.silu()
    for device, dtype, norm_dtype, hidden, eps, width in sorted(muse_glimmer_kernel_layouts(model), key=str):
        if device.type != "cuda" or dtype not in _SUPPORTED_DTYPES:
            continue
        x = torch.zeros(1, hidden, device=device, dtype=dtype, requires_grad=True)
        weight = torch.zeros(hidden, device=device, dtype=norm_dtype, requires_grad=True)
        gate = torch.zeros(1, width, device=device, dtype=dtype, requires_grad=True)
        up = torch.zeros(1, width, device=device, dtype=dtype, requires_grad=True)
        normed = grouped_rms_norm(x, weight, eps, 1)
        torch.autograd.grad(normed, (x, weight), torch.ones_like(normed))
        mixed = combine(gate, up)
        torch.autograd.grad(mixed, (gate, up), torch.ones_like(mixed))


def apply_muse_glimmer_patches() -> None:
    """Idempotent. Replace the decoder's sandwich-norm and MLP forwards with kernel forwards that fall back to
    upstream's; a moved upstream signature raises."""
    norm_cls = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    mlp_cls = modeling_muse_glimmer.MuseGlimmerTextMLP
    if not getattr(norm_cls.forward, _FORWARD_ATTR, False):
        verify_upstream_parameters(norm_cls.forward, ("self", "x"), "apply_muse_glimmer_patches")
        patch_layer_forward(norm_cls, _centered_norm_forward(norm_cls.forward))
    if not getattr(mlp_cls.forward, _FORWARD_ATTR, False):
        verify_upstream_parameters(mlp_cls.forward, ("self", "x"), "apply_muse_glimmer_patches")
        patch_layer_forward(mlp_cls, _mlp_forward(mlp_cls.forward))
    register_kernel_warmup(warm_muse_glimmer_kernels)
