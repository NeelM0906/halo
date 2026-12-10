<!-- Draft only, not posted. Attach throughput-h200.png. Replace WRITEUP_URL with the public Space address once it is published. -->

Halo now trains Inkling-2-Mini's LoRA SFT 2.9867x faster on one H200: 2,491.2 to 7,440.6 tokens/s/GPU, all 7 checks green on every repeat.

Triton kernels, per-layer CUDA graphs, a TMA grouped GEMM and an aligned LM head, in five rounds.

Writeup: WRITEUP_URL
