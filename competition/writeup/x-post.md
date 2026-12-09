<!-- Draft only, not posted. Attach throughput-h200.png. Replace WRITEUP_URL with the public Space address once it is published. -->

Halo now trains Inkling-2-Mini's LoRA SFT 2.9085x faster on one H200: 2,490.9 to 7,244.7 tokens/s/GPU, geometric mean over the reference row, all 7 training-equivalence checks green on every repeat.

Triton kernels for the elementwise chains and relative attention, per-layer CUDA graphs, and an aligned LM head. Four rounds: 1.48x, 2.27x, 2.66x, 2.91x.

Writeup: WRITEUP_URL
