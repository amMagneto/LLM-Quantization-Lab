"""Hugging Face BF16 baseline: manual prefill + decode loop, one process.

The model is only kept if it fits in RAM and the projected runtime fits the
stage budget. Probe mode estimates the full run before doing it.

Standalone: python bench/hf_bench.py --probe
            python bench/hf_bench.py --run
"""

from __future__ import annotations

import argparse
import gc
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import common


class RssSampler(threading.Thread):
    def __init__(self, interval: float = 0.1):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak = 0.0
        self._stop = threading.Event()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, common.rss_mb())
            except Exception:
                pass
            time.sleep(self.interval)

    def stop(self) -> float:
        self._stop.set()
        self.join(timeout=2)
        return self.peak


def build_prompt(tokenizer, length: int) -> str:
    base = (
        "Quantum computing leverages superposition and entanglement to perform "
        "certain computations that are intractable for classical machines. "
    )
    text = base * (length // 8 + 2)
    ids = tokenizer(text, return_tensors="pt").input_ids[0][:length]
    return tokenizer.decode(ids)


def prefill_decode(model, tokenizer, prompt: str, n_tokens: int) -> tuple[float, float, list[int]]:
    """Return (ttft_s, decode_tok_s, generated_ids). EOS is never used to stop."""
    enc = tokenizer(prompt, return_tensors="pt")
    ids = enc.input_ids
    attn = enc.attention_mask
    torch = __import__("torch")

    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(input_ids=ids, attention_mask=attn, use_cache=True)
    past = out.past_key_values
    next_id = int(torch.argmax(out.logits[:, -1, :], dim=-1))
    ttft = time.perf_counter() - t0

    generated = [next_id]
    t1 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(n_tokens - 1):
            attn = torch.cat([attn, torch.ones((1, 1), dtype=attn.dtype)], dim=1)
            out = model(
                input_ids=torch.tensor([[next_id]], dtype=torch.long),
                attention_mask=attn,
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            next_id = int(torch.argmax(out.logits[:, -1, :], dim=-1))
            generated.append(next_id)
    decode_s = time.perf_counter() - t1
    return ttft, (n_tokens - 1) / decode_s if decode_s > 0 else float("nan"), generated


def hf_dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def load_model(path: Path, dtype_name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, dtype_name)
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=dtype)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(str(path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def project_minutes(ttft_128: float, decode_tps: float, prompt_lens: list[int],
                    warmup: int, reps: int, decode_tokens: int) -> float:
    pp_tps = 128.0 / max(ttft_128, 1e-3)
    total = 0.0
    for L in prompt_lens:
        total += (warmup + reps) * (L / pp_tps + (decode_tokens - 1) / max(decode_tps, 1e-3))
    return total / 60.0


def row_for(variant: str, model_dir: Path, n_params: int, file_bytes: int, prompt_len: int,
            ttft_ms, tps, p95, cv, cold, warm, weights_mb, framework_mb, peak_mb,
            status: str, notes: str = "") -> dict:
    return {
        "run_id": f"{variant}-speed-{int(time.time() * 1000)}-{prompt_len}",
        "timestamp": common.now_iso(),
        "git_sha": common.git_sha(),
        "variant": variant,
        "engine": "hf",
        "n_params": n_params,
        "file_bytes": file_bytes,
        "bits_per_weight": file_bytes * 8 / n_params if n_params else None,
        "prompt_len": prompt_len,
        "batch": 1,
        "kv_type_k": "f16",
        "kv_type_v": "f16",
        "ttft_ms_median": ttft_ms,
        "decode_tok_s_median": tps,
        "decode_tok_s_p95": p95,
        "cv": cv,
        "load_s_cold": cold,
        "load_s_warm": warm,
        "mem_weights_mb": weights_mb,
        "mem_framework_peak_mb": framework_mb,
        "mem_process_peak_mb": peak_mb,
        "ppl": None,
        "kl_mean": None,
        "top1_agree": None,
        "task": None,
        "acc": None,
        "acc_ci_low": None,
        "acc_ci_high": None,
        "flip_rate": None,
        "status": status,
        "cmd": "python bench/hf_bench.py " + ("--probe" if status == "failed" and notes.startswith("skipped") else "--run"),
        "versions": common.library_versions(),
        "notes": notes,
    }


def main() -> int:
    cfg = common.load_config()
    hf = cfg["hf_baseline"]
    model_dir = common.resolve(hf["path"])
    prompt_lens = list(cfg["bench"]["prompt_lens"])
    decode_tokens = cfg["bench"]["decode_tokens"]
    warmup = cfg["bench"]["warmup"]
    reps = cfg["bench"]["hf_reps"]
    max_minutes = float(hf.get("max_projected_minutes", 30))
    out = "results/raw/speed.jsonl"

    p = argparse.ArgumentParser()
    p.add_argument("--probe", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--threads", type=int, default=common.chosen_threads(cfg))
    args = p.parse_args()
    if not (args.probe or args.run or args.smoke):
        p.error("choose --probe, --run or --smoke")

    if not model_dir.exists() or not any(common.safetensors_ok(p) for p in model_dir.glob("*.safetensors")):
        note = "skipped: HF weights missing or incomplete"
        if args.smoke:
            common.append_jsonl(common.RAW / "hf_smoke.jsonl", {
                "ts": common.now_iso(), "variant": hf["name"], "status": "failed",
                "notes": note,
            })
        else:
            for L in prompt_lens:
                common.append_jsonl(out, row_for(hf["name"], model_dir, 0, 0, L, None, None,
                                                 None, None, None, None, None, None, None,
                                                 "failed", note))
        print(note)
        return 1

    avail_gb = common.psutil.virtual_memory().available / 2**30
    need_gb = float(hf.get("min_free_gb", 4.0))
    if avail_gb < need_gb:
        note = (f"skipped: only {avail_gb:.2f} GB RAM free, "
                f"BF16 needs about {need_gb:.1f} GB")
        if args.smoke:
            common.append_jsonl(common.RAW / "hf_smoke.jsonl", {
                "ts": common.now_iso(), "variant": hf["name"], "status": "failed",
                "notes": note,
            })
        elif args.probe:
            print(note)
        else:
            for L in prompt_lens:
                common.append_jsonl(out, row_for(hf["name"], model_dir, 0, 0, L, None, None,
                                                 None, None, None, None, None, None, None,
                                                 "failed", note))
        print(note)
        return 0

    import torch
    torch.set_num_threads(args.threads)

    sampler = RssSampler()
    sampler.start()
    baseline = common.rss_mb()
    t0 = time.perf_counter()
    try:
        model, tokenizer = load_model(model_dir, hf["dtype"])
    except Exception as exc:
        sampler.stop()
        common.append_jsonl(out, row_for(hf["name"], model_dir, 0, 0, 0, None, None, None,
                                         None, None, None, None, None, None, "failed",
                                         f"load failed: {exc}"))
        print(f"HF load failed: {exc}", file=sys.stderr)
        return 1
    cold = time.perf_counter() - t0
    framework_mb = max(common.rss_mb() - baseline, 0.0)
    weights_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20
    n_params = sum(p.numel() for p in model.parameters())
    file_bytes = hf_dir_size(model_dir)

    if args.smoke:
        prompt = build_prompt(tokenizer, 16)
        try:
            ttft, tps, generated = prefill_decode(model, tokenizer, prompt, 2)
        except Exception as exc:
            sampler.stop()
            common.append_jsonl(common.RAW / "hf_smoke.jsonl", {
                "ts": common.now_iso(), "variant": hf["name"], "status": "failed",
                "notes": f"1-token generation failed: {exc}", "load_s": cold,
            })
            print(f"HF smoke failed: {exc}", file=sys.stderr)
            return 1
        peak = sampler.stop()
        first = tokenizer.decode([generated[0]])
        common.append_jsonl(common.RAW / "hf_smoke.jsonl", {
            "ts": common.now_iso(), "variant": hf["name"], "status": "ok",
            "load_s": cold, "ttft_ms": ttft * 1000, "decode_tok_s": tps,
            "first_token": first, "first_token_id": int(generated[0]),
            "n_params": n_params, "mem_weights_mb": weights_mb,
            "mem_framework_peak_mb": framework_mb, "mem_process_peak_mb": peak,
            "notes": "one 16-token prefill, one greedy decode step, EOS not consulted",
        })
        print(f"SMOKE ok: load={cold:.1f}s ttft={ttft*1000:.1f}ms "
              f"decode={tps:.2f}tok/s first_token={first!r} peak={peak:.0f}MB")
        return 0

    probe_prompt = build_prompt(tokenizer, 128)
    try:
        ttft, tps, generated = prefill_decode(model, tokenizer, probe_prompt, 32)
    except Exception as exc:
        sampler.stop()
        common.append_jsonl(out, row_for(hf["name"], model_dir, n_params, file_bytes, 0,
                                         None, None, None, None, cold, None, weights_mb,
                                         framework_mb, common.rss_mb(), "failed",
                                         f"1-token generation failed: {exc}"))
        print(f"HF generation failed: {exc}", file=sys.stderr)
        return 1

    import statistics
    probe_runs = []
    for _ in range(3):
        ttft, tps, _ = prefill_decode(model, tokenizer, probe_prompt, decode_tokens)
        probe_runs.append((ttft, tps))
    ttft_med = statistics.median([r[0] for r in probe_runs])
    tps_med = statistics.median([r[1] for r in probe_runs])
    projected = project_minutes(ttft_med, tps_med, prompt_lens, warmup, reps, decode_tokens)
    print(f"HF probe: TTFT128={ttft_med*1000:.1f} ms decode={tps_med:.2f} tok/s "
          f"projected={projected:.1f} min (cap {max_minutes:.0f})")

    if args.probe:
        sampler.stop()
        print(f"PROJECTED_MINUTES={projected:.2f}")
        return 0

    if projected > max_minutes:
        sampler.stop()
        for L in prompt_lens:
            common.append_jsonl(out, row_for(
                hf["name"], model_dir, n_params, file_bytes, L, None, None, None, None,
                cold, None, weights_mb, framework_mb, sampler.peak, "failed",
                f"skipped: projected {projected:.1f} min > cap {max_minutes:.0f} min"))
        print(f"HF skipped: projection {projected:.1f} min exceeds cap.")
        return 0

    import statistics

    results = {}
    for L in prompt_lens:
        prompt = build_prompt(tokenizer, L)
        for _ in range(warmup):
            prefill_decode(model, tokenizer, prompt, decode_tokens)
        ttfts, tpss = [], []
        for _ in range(reps):
            ttft, tps, _ = prefill_decode(model, tokenizer, prompt, decode_tokens)
            ttfts.append(ttft)
            tpss.append(tps)
        med_ttft = statistics.median(ttfts)
        med_tps = statistics.median(tpss)
        sd = statistics.pstdev(tpss)
        cv = sd / med_tps if med_tps else None
        s = sorted(tpss)
        idx = max(0, min(len(s) - 1, int(round(0.95 * (len(s) - 1)))))
        results[L] = (med_ttft, med_tps, s[idx], cv)
        print(f"hf_bf16 len={L:4d} ttft={med_ttft*1000:.1f} ms decode={med_tps:.2f} tok/s cv={cv:.1%}")

    del model
    gc.collect()
    warm = None
    try:
        t0 = time.perf_counter()
        model2, _ = load_model(model_dir, hf["dtype"])
        warm = time.perf_counter() - t0
        del model2
        gc.collect()
    except Exception:
        warm = None
    peak = sampler.stop()

    for L, (ttft, tps, p95, cv) in results.items():
        common.append_jsonl(out, row_for(
            hf["name"], model_dir, n_params, file_bytes, L,
            ttft * 1000, tps, p95, cv, cold, warm, weights_mb, framework_mb, peak,
            "ok"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
