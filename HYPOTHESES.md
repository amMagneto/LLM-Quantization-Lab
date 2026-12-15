# HYPOTHESES (frozen before benchmark runs)

Hardware: AMD Ryzen 5 6600H (6C/12T), ~7.2 GB RAM, CPU-only, Windows.
Model: Qwen2.5-1.5B-Instruct. Engine: llama.cpp b13171, CPU build.
Decoding: greedy, batch 1. Quality: WikiText-2 test @ 2048 ctx, fixed chunk
count; KL divergence vs GGUF F16 on the same chunks.

These predictions are written before any measured results. They are not
edited afterward.

## Q1. Which variant is Pareto-optimal on quality vs memory vs decode speed?

- Q4_K_M is the knee: effective 4.6-4.9 bits/weight, WikiText-2 PPL within
  +3-6% of F16, decode 2.6-3.2x faster than F16.
- Q5_K_M: +1-2% PPL, ~30% larger than Q4_K_M, only 10-20% faster than F16
  slower than Q4_K_M -> not Pareto-optimal.
- Q8_0: +0-1% PPL, ~60-70% larger than Q4_K_M, 25-40% slower -> not
  Pareto-optimal.
- Q3_K_M: +8-15% PPL for only 8-12% more decode speed than Q4_K_M ->
  borderline; not on the frontier if Q4_K_M stays within 6% PPL.
- Q2_K: +25-50% PPL for only 5-15% more speed than Q3_K_M -> quality cliff,
  not Pareto-optimal.

## Q2. Do fewer bits always mean faster?

- Decode throughput is monotonic F16 < Q8_0 < Q5_K_M < Q4_K_M < Q3_K_M <
  Q2_K, but diminishing: 1.0x, 1.5-1.8x, 2.1-2.4x, 2.6-3.2x, 2.8-3.4x,
  2.9-3.5x versus F16.
- Prefill (TTFT) is much flatter: Q4_K_M only 1.1-1.4x F16 prompt-processing
  speed; Q2_K may be 0-10% slower than Q4_K_M for prefill.
- Mechanism: decode is weight-bandwidth-bound; below ~4 bpw, dequantization,
  attention, sampling, and thread synchronization dominate the marginal
  savings from fewer weight bytes.

## Q3. When does KV cache quantization help vs hurt latency?

- At 512 ctx, KV traffic is <2% of total; q8_0/q4_0 KV changes decode by
  -3% to +1% (net loss or noise), for both F16 and Q4_K_M weights.
- At 4096 ctx: q8_0 KV +0-4%; q4_0 KV +5-12% with Q4_K_M weights, +2-6%
  with F16 weights.
- Flash attention must be active for quantized V. If CPU flash attention
  falls back, q4_0 V will be slower and the expected gain disappears.
- KV PPL at 4096 ctx: q8_0 +0-1%, q4_0 +1-3% versus f16 KV.

## Quality predictions

- WikiText-2 PPL: F16 7.0-7.5; Q8_0 +0-1%; Q5_K_M +1-2%; Q4_K_M +3-6%;
  Q3_K_M +8-15%; Q2_K +25-50%.
- Mean KL vs F16: Q8_0 0.005-0.02; Q5_K_M 0.02-0.05; Q4_K_M 0.05-0.12;
  Q3_K_M 0.15-0.35; Q2_K 0.5-1.5.
- Top-1 token agreement with F16: Q8_0 >99%; Q5_K_M 97-99%; Q4_K_M 94-97%;
  Q3_K_M 88-93%; Q2_K 75-85%.
- HellaSwag (200 tasks): F16 55-62%; Q4_K_M within 4 accuracy points of F16.
- Flip rate F16 -> Q4_K_M: 5-10% of questions change correctness.

## Noise and acceptance rules

- Claim a difference only if it exceeds max(2x run CV, 3% relative).
- CV > 5% is flagged; only the headline variant (Q4_K_M) is rerun.
- HF BF16 baseline is expected to be 1.5-3x slower than GGUF F16 on CPU.
  If its projected benchmark time exceeds 30 minutes, skip it and use GGUF
  F16 as the reference.
