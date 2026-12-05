# Numerical tolerances (S10)

How close the C++ engine's output has to be to the golden files for a test to count as passing, and the measurements behind each number.

Script: `ref/tolerance_study.py` (1B only).

## Measurements

Llama 3.2 1B Instruct, the S01 chat prompt (47 tokens), one forward pass over the whole prompt on the CPU.

| comparison | max abs diff of logits | top token at last position |
|---|---|---|
| HF bf16 vs HF fp32 | **1.05** | same (791) |
| our ref (fp32) vs HF fp32 | **7.8e-5** | same (791) |

Closeness of the greedy choices: HF fp32 on prompt + its 40 greedy output tokens, then the gap between the top-1 and top-2 logit at each of the 40 steps.

| | value |
|---|---|
| smallest top-1 vs top-2 gap | **0.025**, at step 33 |
| text up to that step | "...known for its iconic landmarks such as the Eiffel Tower" → next is " and" |

## What the numbers mean

- **fp32 vs fp32 (7.8e-5) is just rounding noise.** The weights and the math are the same; the only thing that differs is the order of the additions. The C++ engine will have the same kind of error, so this is the realistic scale.
- **bf16 math (1.05) is about 10,000× worse.** It comes purely from the data type (bf16 keeps about 3 significant digits, fp32 about 7), not from a bug.
- **The closest call (0.025) sits between the two.** fp32 noise is about 300× smaller than that gap, so it can't flip a greedy token. A bf16-sized error is 40× bigger, so it could flip step 33, and after that the whole output diverges.

**Consequence for the engine:** weights are stored as bf16, but every kernel must **accumulate in fp32**. Converting bf16 to fp32 is exact, so the engine's error stays at the fp32 scale. Accumulating in bf16 (for speed) would put the error on the wrong side of the 0.025 gap, and exact greedy matching would stop being a fair test.

## Tolerances for the C++ tests

A value passes when `|ours − golden| ≤ atol + rtol · |golden|` (the same rule as `torch.allclose`). The `rtol` part matters for tensors with large values, like the residual stream in later layers.

| test | atol | rtol | why |
|---|---|---|---|
| embedding lookup | 0 (exact) | 0 | a pure copy of bf16 → fp32, no arithmetic |
| elementwise ops: RoPE, residual add, SwiGLU | 1e-5 | 1e-5 | at most a few operations per value |
| RMSNorm | 1e-5 | 1e-5 | one sum of squares per row (2048 or 3072 values); a different addition order barely shows |
| matmul outputs: q/k/v, attention (pre-o_proj), o_proj, MLP out | 1e-4 | 1e-4 | thousands of additions per output, so the order differences add up |
| one full layer's output (later layers) | 1e-4 | 1e-4 | same as matmuls; rtol covers the growing values |
| final logits | 1e-3 | 0 | about 13× above the measured 7.8e-5, still about 25× below the 0.025 gap |
| greedy tokens (40 for 1B, 50 for 3B) | exact | — | the gap analysis says fp32 noise can't flip a token |

These per-op numbers are **starting points**. The only one measured directly is the full-logits one. The per-op numbers follow from it (each op adds less error than the whole model does), and they match the thresholds that passed in S03–S06 (1e-5 for embedding/RMSNorm/RoPE, 1e-4 for attention, 1e-3 for logits).

## Caveats

- These are CPU-vs-CPU measurements. GPU kernels add up in a different order and use fused multiply-add, so the first kernel tests (S19 onward) should **log the actual max diff**, not just pass or fail. If a value lands near its threshold, revisit it here instead of quietly loosening it.
- The gap was measured on one prompt with 1B. Other prompts can have closer calls. If a greedy test ever fails on one token while the logits are within tolerance, check the gap at that step before suspecting a bug.
- Do not loosen a threshold to make a test pass. A logit diff near 1 means bf16 accumulation or a real bug, not noise.
