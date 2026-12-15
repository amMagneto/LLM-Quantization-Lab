# Roofline

Measured copy bandwidth: 21.67 GB/s (best of 5, 64 MiB buffer).

| variant | bpw | weights MB | ceiling tok/s | measured tok/s | utilization |
|---|---:|---:|---:|---:|---:|
| f16 | 16.03 | 2950.4 | 6.87 | 7.61 | 1.11 |
| q8_0 | 8.53 | 1570.3 | 12.68 | 13.07 | 1.03 |
| q5_k_m | 5.83 | 1072.9 | 18.25 | 16.71 | 0.92 |
| q4_k_m | 5.11 | 940.4 | 20.67 | 21.03 | 1.02 |
| q3_k_m | 4.27 | 786.0 | 24.45 | 23.38 | 0.96 |
| q2_k | 3.50 | 645.0 | 29.34 | 23.76 | 0.81 |

Ceiling uses f16 KV and effective context = prompt_len + 128. Utilization above 1.0 means the copy benchmark understates sustained read bandwidth; treat the ceiling as a lower bound.
