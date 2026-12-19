# QuantLab: Qwen2.5-1.5B quantization on cpu-only laptop
<img width="236" height="157" alt="Why no one can agree on what quantum physics_" src="https://github.com/user-attachments/assets/5c68824b-6984-4ac0-bfe8-c0146431e4f0" />


Reproducible comparison of llama.cpp GGUF quantizations of
Qwen2.5-1.5B-Instruct on size, memory, latency, and quality, plus a KV-cache
quantization study.

The repo has two layers:

- **`lab.py`** — the day-to-day quantization lab. Inspect GGUFs, convert a local
  Hugging Face checkpoint to GGUF, quantize any GGUF, run a short generation, or
  run an ad-hoc benchmark without editing the study configuration.
- **`make.py`** — the reproducible benchmark pipeline for the fixed
  Qwen2.5-1.5B study and its generated report.

Hardware target: AMD Ryzen 5 6600H (6 cores / 12 threads), ~7.2 GB RAM,
Windows, **no GPU**. This is why the lab uses llama.cpp CPU builds and why
bitsandbytes NF4/INT8, CUDA kernels, AWQ/GPTQ and vLLM are out of scope.

## Quick start (Windows)

**Fresh clone:** model weights and llama.cpp binaries are not committed to git
(see `.gitignore`), so first complete step 1 of *Downloading the models* below,
then run:

```powershell
cd quantlab
python -m venv .venv --system-site-packages
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python make.py full
```

`full` runs setup, model download, GGUF conversion/quantization, sanity
generation, thread sweep, speed, PPL/KL, optional HellaSwag, KV grid,
roofline, and the report. Every stage is also a separate target:

```powershell
.\.venv\Scripts\python make.py setup
.\.venv\Scripts\python make.py download
.\.venv\Scripts\python make.py variants
.\.venv\Scripts\python make.py sanity
.\.venv\Scripts\python make.py smoke      # HF BF16 1-token Stage A check
.\.venv\Scripts\python make.py threads
.\.venv\Scripts\python make.py speed
.\.venv\Scripts\python make.py quality
.\.venv\Scripts\python make.py tasks
.\.venv\Scripts\python make.py kv
.\.venv\Scripts\python make.py roofline
.\.venv\Scripts\python make.py report
```

## Downloading the models

Model files are **not in this repo**: `models/` and `vendor/` are gitignored,
so a fresh clone contains no weights and no llama.cpp binaries, and
`make.py full` / `lab.py` fail at `setup` / `doctor` until they are fetched.
Allow ≈11 GB free disk for the models (≈2.9 GB HF weights + ≈7.8 GB generated
GGUFs). `make.py full` already performs steps 2–3 below; only step 1 must be
done manually first (on Windows there is no vendor download script —
`make.py setup` merely verifies the binaries exist).

### 1. llama.cpp (`vendor/`, one-time prerequisite)

QuantLab uses the pinned llama.cpp **b13171** build, never a locally compiled
one on Windows. The expected layout (`configs/variants.yaml`) is:

- `vendor/llama.cpp/` — prebuilt Windows x64 CPU binaries (`llama-bench.exe`,
  `llama-cli.exe`, `llama-quantize.exe`, `llama-perplexity.exe` plus ggml DLLs).
  All benchmarking and quantization shells out to these.
- `vendor/llama.cpp-src/llama.cpp-b13171/` — matching source tree. Only two
  parts are used: `convert_hf_to_gguf.py` (HF → GGUF conversion) and `gguf-py/`
  (GGUF metadata reading). The rest of the tree is unused on Windows.
- `vendor/downloads/` — the original zip archives; nothing reads them at
  runtime, they are kept only as a cache/provenance.

```powershell
New-Item -ItemType Directory -Force vendor\downloads, vendor\llama.cpp, vendor\llama.cpp-src | Out-Null
Invoke-WebRequest https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-win-cpu-x64.zip -OutFile vendor\downloads\llama-b13171-bin-win-cpu-x64.zip
Expand-Archive vendor\downloads\llama-b13171-bin-win-cpu-x64.zip -DestinationPath vendor\llama.cpp -Force
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp vendor\llama.cpp-src\llama.cpp-b13171
```

On Linux/macOS use `scripts/setup_llamacpp.sh` instead (builds from source).

### 2. Hugging Face weights (`models/hf/`)

```powershell
.\.venv\Scripts\python make.py download
```

Downloads `Qwen/Qwen2.5-1.5B-Instruct` (`model.safetensors`, ≈2.9 GB, plus
config/tokenizer files) into `models/hf/Qwen2.5-1.5B-Instruct/` with a
resumable `curl`. Re-running is safe: valid weights are skipped and an
interrupted download resumes from the `.part` file.

### 3. GGUF variants (`models/gguf/`)

```powershell
.\.venv\Scripts\python make.py variants
```

Generates the benchmark models locally — it converts the HF checkpoint to
GGUF F16 with the vendored converter, then runs `llama-quantize` for
`Q8_0`, `Q5_K_M`, `Q4_K_M`, `Q3_K_M`, `Q2_K` (≈7.8 GB total in
`models/gguf/`). They are built, not downloaded prebuilt, so the benchmark
hashes its own conversions.

Verify everything is in place:

```powershell
.\.venv\Scripts\python lab.py doctor   # binaries + converter "ok", valid models > 0
.\.venv\Scripts\python lab.py models
```

For `lab.py` only (not the `make.py` benchmark, which expects its exact
variant paths), any `.gguf` dropped into `models/gguf/` will be listed and
can be generated/benchmarked.

## Lab CLI

Use `lab.py` for interactive quantization work on arbitrary local models:

```powershell
.\.venv\Scripts\python lab.py doctor
.\.venv\Scripts\python lab.py models
.\.venv\Scripts\python lab.py inspect models\gguf\qwen2.5-1.5b-instruct-q4_k_m.gguf
.\.venv\Scripts\python lab.py quantize --input models\gguf\qwen2.5-1.5b-instruct-f16.gguf `
  --output models\gguf\my-q4_k_m.gguf --type Q4_K_M --dry-run
.\.venv\Scripts\python lab.py quantize --input models\gguf\qwen2.5-1.5b-instruct-f16.gguf `
  --output models\gguf\my-q4_k_m.gguf --type Q4_K_M
.\.venv\Scripts\python lab.py convert --hf-dir models\hf\Qwen2.5-1.5B-Instruct `
  --output models\gguf\my-f16.gguf --outtype f16
.\.venv\Scripts\python lab.py generate --model models\gguf\my-q4_k_m.gguf `
  --prompt "The capital of France is" --tokens 32
.\.venv\Scripts\python lab.py bench --model models\gguf\my-q4_k_m.gguf `
  --prompt-lens 128,512 --decode-tokens 64 --reps 1
.\.venv\Scripts\python -m unittest discover -s tests -v
```

Lab quantize/convert/generate/bench runs append rows to
`results/raw/lab_*.jsonl` and keep full logs under `logs/lab/`. The benchmark
pipeline remains available through the `make.py` targets above; `make kv` is
resumable and skips KV cells already completed under explicit Flash Attention.

If GNU make is available:

```sh
make all     # python make.py report: regenerate every table and plot from raw JSONL
make full    # python make.py full
```

## Layout

```text
quantlab/
  README.md  HYPOTHESES.md  FINDINGS.md  ENV.md
  Makefile  make.py  lab.py  common.py  requirements.txt
  tests/                          # stdlib unittest suite for lab + KV gating
  configs/variants.yaml
  scripts/setup_llamacpp.sh      # generic pinned source build (Linux/macOS)
  scripts/make_variants.sh
  scripts/download_data.sh
  bench/gguf_bench.py            # llama-bench wrapper, one variant per process
  bench/hf_bench.py              # HF BF16 manual prefill/decode loop
  bench/kv_sweep.py              # KV grid + KV perplexity
  evals/ppl_kl.py                # llama-perplexity + KL divergence
  evals/task_eval.py             # HellaSwag task mode + bootstrap/flip rate
  analysis/bandwidth.py          # measured copy bandwidth + roofline
  analysis/make_report.py        # raw JSONL -> tables, plots, FINDINGS.md
  data/                          # WikiText-2 test, HellaSwag, Winogrande
  models/hf/                     # HF snapshot (downloaded)
  models/gguf/                   # F16 + quantized GGUFs
  vendor/llama.cpp/              # pinned b13171 prebuilt Windows CPU binaries
  vendor/llama.cpp-src/          # matching source (converter, gguf-py)
  results/raw/*.jsonl            # append-only raw rows
  results/sanity/                # fixed-prompt generations
  results/report/                # generated CSV/MD/PNG
```

## Pinned versions

See `ENV.md` (generated by `make.py setup`) and `requirements.txt`.
llama.cpp is pinned to release **b13171**, Windows x64 CPU prebuilt binaries,
with the matching source tree used only for `convert_hf_to_gguf.py` and
`gguf-py`. No local compile is required on Windows.

## Measurement design

- **One source checkpoint** for every variant: `Qwen/Qwen2.5-1.5B-Instruct`.
- **Variants:** GGUF F16, Q8_0, Q5_K_M, Q4_K_M, Q3_K_M, Q2_K. No HF NF4/INT8
  (CUDA-oriented and unreliable on this CPU-only Windows box).
- **HF BF16 baseline:** optional. A probe projects the full runtime; if it
  exceeds `hf_baseline.max_projected_minutes` it is logged as `failed` with a
  "skipped" note, and GGUF F16 is the reference.
- **Speed:** llama-bench, `-p` prefill runs and `-p 0 -n 256 -d L` decode
  runs, prompt lengths 128/512/2048, 5 repetitions, batch 1, greedy equivalent
  (llama-bench generates random tokens and never stops on EOS). Each variant
  runs in a fresh process. Median, p95 (mean + 1.645 sd), CV from llama-bench
  stddev. High-CV rows are flagged; only Q4_K_M is rerun once.
- **Memory:** process peak RSS sampled from outside the benchmark process.
  Weight file size and (for HF) parameter bytes are reported separately.
- **Quality:** WikiText-2 test, context 2048, a fixed chunk count chosen from a
  one-chunk probe so all variants get identical data. F16 saves logits with
  `--kl-divergence-base`; every quant runs `--kl-divergence` against it.
- **Tasks:** llama-perplexity `--hellaswag --hellaswag-tasks 200` on F16 and
  Q4_K_M. Per-task correctness is reconstructed from cumulative accuracy rows;
  bootstrap 95% CI (2000 resamples, seed 1234) and flip rate vs F16.
- **KV:** weights {F16, Q4_K_M} x KV {f16, q8_0, q4_0} x context {512, 4096},
  batch 1. Flash attention state is parsed from llama.cpp logs; quantized V
  rows without verified FA are not accepted as valid. KV PPL at 4096 is run
  for each KV type on F16 weights.
- **Roofline:** a multithreaded `memmove` copy benchmark measures practical
  bandwidth. `ceiling = bandwidth / (weight_bytes + kv_bytes_per_token * ctx)`
  and `utilization = measured / ceiling`.
- **Determinism:** fixed seed, greedy decoding where sampling exists, identical
  prompts and data files. Data hashes are recorded in `ENV.md`.
- **Failure policy:** OOM and failures are logged with status `oom` or
  `failed`; nothing is fabricated. Raw JSONL is append-only and never edited by
  hand.

## Runtime

The hard cap is 240 minutes for the benchmark pipeline. Planned allocations are
in `configs/variants.yaml`. Actual per-stage durations are appended to
`results/raw/stage_times.jsonl` and shown by `python make.py status`.
If time runs short, the pipeline skips KV contexts/tasks rather than silently
reducing the number of variants.

## Results

Only one model was tested: **Qwen/Qwen2.5-1.5B-Instruct** (1.54B params),
converted locally to GGUF F16 and quantized to Q8_0, Q5_K_M, Q4_K_M, Q3_K_M
and Q2_K. Engine: llama.cpp b13171 (CPU) on an AMD Ryzen 5 6600H with
~7.2 GB RAM and no GPU; the thread sweep selected 4 threads
(`results/chosen_threads.json`). The HF BF16 baseline was skipped — only
1.73 GB RAM was free vs ~4.0 GB needed — so GGUF F16 is the reference
(`results/report/speed.csv`:5-7). All tables below come from
`results/report/master.csv` / `master.md`, regenerated from
`results/raw/*.jsonl` by `make all`; the narrative comparison against the
frozen `HYPOTHESES.md` is in [`FINDINGS.md`](FINDINGS.md).

### Size and speed (llama-bench, batch 1)

| variant | size MB | bpw | decode tok/s @128 | @512 | @2048 | TTFT @2048 (ms) | peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| F16 | 2950.4 | 16.03 | 7.06 | 7.90 | 7.61 | 19634.9 | 3131.1 |
| Q8_0 | 1570.3 | 8.53 | 15.53 | 15.01 | 13.07 | 19692.9 | 1768.8 |
| Q5_K_M | 1072.9 | 5.83 | 22.51 | 21.29 | 16.71 | 10334.2 | 1274.5 |
| Q4_K_M | 940.4 | 5.11 | 24.70 | 23.38 | 21.03 | 10711.6 | 1738.3 |
| Q3_K_M | 786.0 | 4.27 | 27.65 | 25.98 | 23.38 | 11332.4 | 1227.4 |
| Q2_K | 645.0 | 3.50 | 25.38 | 21.85 | 23.76 | 12338.7 | 850.2 |

### Quality (WikiText-2 test, ctx 2048, 6 fixed chunks; KL vs F16)

| variant | PPL | delta vs F16 | KL vs F16 | top-1 agree % |
|---|---:|---:|---:|---:|
| F16 | 8.428 | 0.0% | 0.00000 | 100.00 |
| Q8_0 | 8.451 | +0.3% | 0.00178 | 97.20 |
| Q5_K_M | 8.550 | +1.4% | 0.01950 | 92.20 |
| Q4_K_M | 8.851 | +5.0% | 0.05036 | 88.12 |
| Q3_K_M | 10.102 | +19.9% | 0.17067 | 78.71 |
| Q2_K | 21.649 | +156.9% | 0.94548 | 55.26 |

HellaSwag (200 tasks, F16 and Q4_K_M only): F16 **65.0%** [58.5, 71.5];
Q4_K_M **64.0%** [57.0, 71.0], flip rate 5.0% (6 F16-right→quant-wrong,
4 reverse, n=200).

### Findings

- **Q4_K_M is the knee.** All six variants sit on the size/quality Pareto
  frontier. Q4_K_M is 31.9% of F16's size with KL 0.05036 and decodes at
  21.03 tok/s @2048 (**2.76× F16**, 1.83× prefill). Stepping up to Q5_K_M
  costs ~14% more size for KL 0.01950; Q8_0 is nearly lossless (+0.3% PPL).
- **Fewer bits = faster decode**, monotonic within 3% at 2048: speedups vs
  F16 are Q8_0 1.72×, Q5_K_M 2.20×, Q4_K_M 2.76×, Q3_K_M 3.07×, Q2_K 3.12×.
- **Q2_K is a quality cliff:** PPL +156.9% vs F16 for only +13.0% decode
  over Q4_K_M. Q3_K_M already degrades PPL by +19.9%.
- **KV cache:** with F16 KV, decode falls from ctx 512 to 4096 (F16 weights
  3.97→2.33 tok/s, −41.2%; Q4_K_M weights 16.58→14.12 tok/s, −14.9%).
  `q8_0` KV is valid only with explicit `-fa on` (PPL ≈ F16 KV: 9.145 vs
  9.147 @512, 10.049 vs 10.032 @4096 on F16 weights) and is the fastest KV
  decode on Q4_K_M weights (19.02 tok/s @512, 16.67 @4096). `q4_0` KV is
  numerically broken on this CPU backend even with Flash Attention
  (PPL 1751 @512 / 4925 @4096) — all `q4_0` KV cells are rejected. Some
  F16-weight `q8_0` decode cells were noisy (CV up to 90.7%).
- **Roofline:** measured copy bandwidth 21.67 GB/s; utilization 0.81–1.11.
  Values above 1.0 (F16, Q8_0, Q4_K_M) mean the copy benchmark understates
  sustained bandwidth, so the ceiling is a lower bound
  (`results/report/roofline.md`).
- **Prediction misses:** Q8_0 and Q5_K_M KL landed below the frozen ranges,
  Q3_K_M and Q2_K PPL deltas above them, and Q4_K_M prefill was faster than
  predicted. Largest speed CV was 11.0% (Q2_K @128) — see
  [`FINDINGS.md`](FINDINGS.md) §5 for details.

### Plots

![Quality vs size: KL vs file size with Pareto frontier on Q2_K, Q3_K_M, Q4_K_M, Q5_K_M, Q8_0, F16](results/report/quality_vs_size.png)

![Decode tok/s (@2048) vs KL divergence](results/report/decode_vs_quality.png)

![KV-cache decode tok/s vs context (512/4096) by KV type; q4_0 V cells rejected](results/report/kv_decode_vs_ctx.png)

![Roofline utilization: measured vs copy-bandwidth ceiling](results/report/roofline_utilization.png)

### Report artifacts

- [`results/report/master.md`](results/report/master.md) /
  [`master.csv`](results/report/master.csv): all variants and metrics;
  [`speed.csv`](results/report/speed.csv),
  [`quality.csv`](results/report/quality.csv),
  [`tasks.csv`](results/report/tasks.csv),
  [`kv.csv`](results/report/kv.csv),
  [`roofline.csv`](results/report/roofline.csv) /
  [`roofline.md`](results/report/roofline.md).
- `results/raw/*.jsonl`: append-only raw measurements behind every table.
- [`FINDINGS.md`](FINDINGS.md): comparison with the frozen
  [`HYPOTHESES.md`](HYPOTHESES.md), surprises, and what was not tested;
  [`ENV.md`](ENV.md): pinned environment and data hashes.

## Scope notes

- Contexts 2048/8192/16384 for KV were omitted by the 4-hour cap; only 512 and
  4096 were run.
- Only HellaSwag was run; ARC-Easy/GSM8K were not.
- No AWQ, GPTQ, vLLM, Nsight, W8A8/FP8, imatrix, or GPU kernels.
- OS file cache is not dropped, so "cold" load means first process load per
  variant, not a cold disk.
