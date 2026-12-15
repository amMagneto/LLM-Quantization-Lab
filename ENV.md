# Environment

Generated: 2026-12-15T11:06:04.073952+00:00

## Hardware
- CPU: AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD (6 cores / 12 logical)
- RAM: 7.19 GB total, 1.33 GB available at setup
- GPU: none (CPU-only run)
- OS: Windows-11-10.0.26300-SP0
- Free disk: 78.8 GB

## Toolchain
- Python: 3.12.2 (C:\Users\Asim\Desktop\QuantBench\quantlab\.venv\Scripts\python.exe)
- torch: 2.13.0
- transformers: 5.6.1
- numpy: 1.26.4
- sentencepiece: 0.2.3
- llama.cpp: b13171 (prebuilt win-cpu-x64, see vendor/llama.cpp)
- bitsandbytes: not installed; NF4/INT8 are out of scope on this CPU-only box

## llama.cpp build
```
CMD: C:\Users\Asim\Desktop\QuantBench\quantlab\vendor\llama.cpp\llama-bench.exe --version
version: 1.1.1-dev (build 13171, commit 88405c1af)
built with Clang 22.1.8 for Windows x86_64
```

## Data files (sha256)
- `data\wikitext-2-raw\wiki.test.raw`: `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`
- `data\hellaswag_val_full.txt`: `d572539320eb2050e858ca34b495bbe2103e3b3f1391a9c3bcdf215b0bb93bd1`
- `data\winogrande-debiased-eval.csv`: `6726173ef65ffdc4abb0d28b755375d288ffb3eb41633bd833288c411c8ebf7c`

## Notes
- OS file cache is not dropped between runs; `load_s_cold` is the first
  process load per variant, `load_s_warm` is the median of later loads.
- All benchmarks use the pinned prebuilt release; no local compilation.
