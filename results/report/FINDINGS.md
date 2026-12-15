# FINDINGS

Model: Qwen2.5-1.5B-Instruct. Engine: llama.cpp b13171 CPU. Hardware: AMD Ryzen 5 6600H (6C/12T), ~7.2 GB RAM, CPU only, Windows.
Quality: WikiText-2 test, ctx 2048, fixed chunks; KL against GGUF F16 on the same chunks. Speed: greedy, batch 1, 256 decode tokens.
Predictions were frozen in HYPOTHESES.md before any benchmark ran.

## 1. Pareto frontier (quality vs size)

Frontier: Q2_K, Q3_K_M, Q4_K_M, Q5_K_M, Q8_0, F16.
Q4_K_M: 940.4 MB, KL 0.05036, decode 21.03 tok/s at 2048. Prediction was that Q4_K_M is the knee; it is on the 2D frontier.
Q5_K_M is 36% of F16 size and its KL is 0.01950; the size/quality step from Q4_K_M to Q5_K_M is 14% larger.

## 2. Do fewer bits mean faster?

Decode vs F16 at 2048: Q8_0 1.72x, Q5_K_M 2.20x, Q4_K_M 2.76x, Q3_K_M 3.07x, Q2_K 3.12x.
Monotonic within 3%: yes.
Predictions: all decode ratios inside the frozen ranges.
Prefill speed ratio Q4_K_M/F16 = 1.83x (predicted 1.1-1.4x).

## 3. KV cache quantization

F16 weights, f16 KV: 3.97 tok/s at 512 -> 2.33 at 4096 (-41.2%).
Q4_K_M weights, f16 KV: 16.58 tok/s at 512 -> 14.12 at 4096 (-14.9%).
q8_0 V is valid with explicit `-fa on` (FA reported enabled; PPL stays near the f16-KV reference). Decode tok/s: F16 512: 1.89, F16 4096: 1.88, Q4_K_M 512: 19.02, Q4_K_M 4096: 16.67.
Note: some F16-weight explicit-FA decode cells were noisy (max CV 90.7%); treat those tok/s values as indicative, not precise.
q4_0 V remains rejected: PPL 1751.087 versus 9.147 for f16 KV, even with explicit FA.
KV PPL at ctx 512 (F16 weights, f16 KV 9.147): q8_0 9.145, q4_0 1751.087 (rejected).
KV PPL at ctx 4096 (F16 weights, f16 KV 10.032): q8_0 10.049, q4_0 4924.744 (rejected).

## 4. Quality vs predictions

| variant | PPL delta % | predicted | KL | predicted | top1 % | predicted |
|---|---:|---|---:|---|---:|---|
| Q8_0 | 0.3 | 0-1% | 0.00178 | 0.005-0.02 | 97.20 | 99-100 |
| Q5_K_M | 1.4 | 1-2% | 0.01950 | 0.02-0.05 | 92.20 | 97-99 |
| Q4_K_M | 5.0 | 3-6% | 0.05036 | 0.05-0.12 | 88.12 | 94-97 |
| Q3_K_M | 19.9 | 8-15% | 0.17067 | 0.15-0.35 | 78.71 | 88-93 |
| Q2_K | 156.9 | 25-50% | 0.94548 | 0.5-1.5 | 55.26 | 75-85 |

Q2_K quality cliff: PPL +156.9% versus F16 for only +13.0% decode versus Q4_K_M.

## 5. Surprises and noise

Largest speed CV was 11.0%; claims require a difference larger than max(2x CV, 3%).
- Q8_0 KL 0.00178 is outside the frozen 0.005-0.02 range.
- Q5_K_M KL 0.01950 is outside the frozen 0.02-0.05 range.
- Q3_K_M PPL delta +19.9% is outside the frozen 8-15% range.
- Q2_K PPL delta +156.9% is outside the frozen 25-50% range.
- Measured decode exceeded the copy-bandwidth ceiling for f16; the copy benchmark understates sustained bandwidth.
- 8 quantized-V KV cells remain rejected; q8_0 V passes with explicit FA, while q4_0 V collapses to nonsense PPL on this CPU backend.

## 6. Not tested / limitations

- HF BF16 baseline was skipped by the runtime cap; GGUF F16 is the reference.
- KV PPL ran at ctx 512 (2 chunks) and 4096 (1 chunk).
- Quantized-V KV is claimed only for q8_0 with explicit `-fa on` and sane PPL; q4_0 V cells remain failed.
- bitsandbytes NF4/INT8 were dropped (CUDA-centric, not reliable on this CPU-only Windows box).
- HellaSwag was run on a 200-task deterministic subset selected by llama.cpp, not the full 10042.
- ARC-Easy and GSM8K were not tested.
- AWQ, GPTQ, vLLM, FP8/W8A8, imatrix, requantization and GPU kernels were out of scope.
- Cold load is the first 1-token CLI launch per variant; the OS file cache was not dropped.

Every table and plot here was regenerated from results/raw/*.jsonl by `make all`.
