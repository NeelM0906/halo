"""Time torch's fused ``F.rms_norm`` against Liger's Triton RMSNorm at Inkling-2-Mini's width on one GPU, the weight
multiplied in fp32 (the family's gemma casting mode), forward and forward+backward with the weight frozen, on bf16 and
fp32 inputs. Prints one line per (input dtype, tokens, kernel) with its time and effective bandwidth.

    python scripts/opt_inkling/bench_rms_norm.py --tokens 4096 --tokens 16384"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F
import triton
from liger_kernel.ops.rms_norm import LigerRMSNormFunction

HIDDEN, EPS = 2304, 1e-6


def _torch_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (F.rms_norm(x.float(), (HIDDEN,), eps=EPS) * weight.float()).to(x.dtype)


def _fused_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (HIDDEN,), weight, eps=EPS)


def _liger_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return LigerRMSNormFunction.apply(x, weight, EPS, 0.0, "gemma", False)


def _bench(tokens: int, dtype: torch.dtype) -> None:
    x = torch.randn(tokens, HIDDEN, device="cuda", dtype=dtype, requires_grad=True)
    weight = torch.randn(HIDDEN, device="cuda", dtype=torch.bfloat16)
    reference = _torch_norm(x.detach().double(), weight.double())
    grad = torch.randn(tokens, HIDDEN, device="cuda", dtype=dtype)
    moved = 2 * x.numel() * x.element_size()
    for label, fn in (("F.rms_norm fused", _fused_norm), ("eager fp32", _torch_norm), ("liger gemma", _liger_norm)):
        try:
            out = fn(x, weight)
            error = ((out.double() - reference).norm() / reference.norm()).item()
            with torch.no_grad():
                forward = triton.testing.do_bench(lambda fn=fn: fn(x, weight), warmup=10, rep=50)

            def both(fn=fn):
                torch.autograd.grad(fn(x, weight), x, grad)

            total = triton.testing.do_bench(both, warmup=10, rep=50)
        except Exception as error:  # noqa: BLE001 - a kernel that refuses the shape is a result of the bench
            print(f"{str(dtype):<15} T={tokens:<6} {label:<18} failed: {type(error).__name__}: {str(error)[:100]}")
            continue
        print(
            f"{str(dtype):<15} T={tokens:<6} {label:<18} fwd {forward * 1e3:7.1f} us ({moved / forward / 1e6:5.0f} GB/s)"
            f"  fwd+bwd {total * 1e3:7.1f} us  err {error:.1e}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokens", type=int, action="append")
    args = parser.parse_args()
    print(torch.__version__, triton.__version__, torch.cuda.get_device_name(), flush=True)
    for dtype in (torch.bfloat16, torch.float32):
        for tokens in args.tokens or (1024, 4096, 16384):
            _bench(tokens, dtype)


if __name__ == "__main__":
    main()
