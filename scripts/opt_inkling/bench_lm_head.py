"""Time Inkling-2-Mini's LM head (``[T, 2304] x [200058, 2304]^T``, frozen) on one GPU: the forward and the input
gradient as ``F.linear`` runs them, whose 200,058-wide rows leave cuBLAS a 2-element alignment, against the same
products read and written through rows padded to a multiple of 64. Prints ms per GEMM and the largest relative error
against the unpadded product.

    python scripts/opt_inkling/bench_lm_head.py --tokens 1024 --tokens 16384"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F
import triton

HIDDEN, VOCAB = 2304, 200058
PADDED = -(-VOCAB // 64) * 64
ALIGNED = VOCAB // 8 * 8


def _rel(x: torch.Tensor, ref: torch.Tensor) -> float:
    return ((x.float() - ref.float()).norm() / ref.float().norm()).item()


def _bench(label: str, fn, ref: torch.Tensor | None = None) -> torch.Tensor:
    out = fn()
    ms = triton.testing.do_bench(fn, warmup=5, rep=40)
    error = f"err {_rel(out, ref):.1e}" if ref is not None else ""
    print(f"  {label:<44} {ms:8.3f} ms  {error}", flush=True)
    return out


def _split_forward(hidden: torch.Tensor, weight: torch.Tensor, out_padded: torch.Tensor) -> torch.Tensor:
    """The head's first ``ALIGNED`` rows in one GEMM a multiple of 8 wide, the rest in a sliver."""
    torch.mm(hidden, weight[:ALIGNED].t(), out=out_padded[:, :ALIGNED])
    torch.mm(hidden, weight[ALIGNED:].t(), out=out_padded[:, ALIGNED:VOCAB])
    return out_padded[:, :VOCAB]


def _split_input_grad(grad_padded: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``grad @ weight`` contracted over the first ``ALIGNED`` rows, the sliver added in the same GEMM's epilogue."""
    sliver = torch.mm(grad_padded[:, ALIGNED:VOCAB], weight[ALIGNED:])
    return torch.addmm(sliver, grad_padded[:, :ALIGNED], weight[:ALIGNED])


def _bench_tokens(tokens: int, weight: torch.Tensor, padded_weight: torch.Tensor) -> None:
    print(f"T={tokens}", flush=True)
    hidden = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
    grad = torch.randn(tokens, VOCAB, device="cuda", dtype=torch.float32)
    out_padded = torch.empty(tokens, PADDED, device="cuda", dtype=torch.bfloat16)
    grad_padded = torch.zeros(tokens, PADDED, device="cuda", dtype=torch.bfloat16)

    ref = _bench("fwd F.linear (ld 200058)", lambda: F.linear(hidden, weight))
    _bench("fwd mm into padded rows", lambda: torch.mm(hidden, weight.t(), out=out_padded[:, :VOCAB]), ref)
    _bench("fwd padded weight, sliced", lambda: F.linear(hidden, padded_weight)[:, :VOCAB], ref)
    _bench("fwd split at a multiple of 8", lambda: _split_forward(hidden, weight, out_padded), ref)
    _bench("cast fwd: contiguous bf16 -> fp32", lambda: ref.float())
    _bench("cast fwd: padded rows bf16 -> fp32", lambda: out_padded[:, :VOCAB].float())

    grad_bf16 = grad.to(torch.bfloat16)
    ref_dx = _bench("dX mm (ld 200058)", lambda: torch.mm(grad_bf16, weight))
    grad_padded[:, :VOCAB] = grad_bf16
    _bench("dX mm, padded rows, K 200058", lambda: torch.mm(grad_padded[:, :VOCAB], weight), ref_dx)
    _bench("dX mm, padded rows and weight, K padded", lambda: torch.mm(grad_padded, padded_weight), ref_dx)
    _bench("dX split at a multiple of 8", lambda: _split_input_grad(grad_padded, weight), ref_dx)
    _bench("cast bwd: fp32 -> contiguous bf16", lambda: grad.to(torch.bfloat16))
    _bench("cast bwd: fp32 -> padded rows bf16", lambda: grad_padded[:, :VOCAB].copy_(grad))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokens", type=int, action="append")
    args = parser.parse_args()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    torch.manual_seed(0)
    weight = torch.randn(VOCAB, HIDDEN, device="cuda", dtype=torch.bfloat16) * HIDDEN**-0.5
    padded_weight = torch.zeros(PADDED, HIDDEN, device="cuda", dtype=torch.bfloat16)
    padded_weight[:VOCAB] = weight
    for tokens in args.tokens or (1024, 4096, 16384):
        _bench_tokens(tokens, weight, padded_weight)


if __name__ == "__main__":
    main()
