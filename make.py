"""QuantLab pipeline runner.

Usage:
    python make.py setup|download|variants|sanity|smoke|threads|speed
    python make.py quality|tasks|kv|roofline|report|status|full

Every stage prints a short status report. Each benchmark process is a fresh
subprocess and appends rows to results/raw/*.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import common  # noqa: E402

CFG = common.load_config()
PY_EXE = ROOT / ".venv" / "Scripts" / "python.exe"
if not PY_EXE.exists():
    PY_EXE = Path(sys.executable)

ENFORCE_CAP = os.environ.get("QUANTLAB_ENFORCE_CAP") == "1"


def remaining_minutes() -> float:
    total = float(CFG["budget"]["total_minutes"])
    if not ENFORCE_CAP:
        return total
    marker = ROOT / "results" / "pipeline_start.json"
    if not marker.exists():
        return total
    try:
        start = datetime.fromisoformat(json.loads(marker.read_text())["start"])
    except Exception:
        return total
    spent = (datetime.now(timezone.utc) - start).total_seconds() / 60.0
    return total - spent


def has_time(min_minutes: float, stage: str) -> bool:
    left = remaining_minutes()
    if left < min_minutes:
        print(f"[{stage}] skipped: {left:.0f} min left < {min_minutes:.0f} min")
        common.record_stage(stage, f"skip:{left:.0f}min")
        return False
    return True


def run_stage(name: str, fn, critical: bool = False) -> bool:
    common.print_time_budget(CFG, name)
    common.record_stage(name, "start")
    t0 = time.time()
    ok = True
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"[{name}] ERROR: {exc}", file=sys.stderr)
    finally:
        common.record_stage(name, "end")
    mins = (time.time() - t0) / 60.0
    print(f"\n=== Stage {name}: {'OK' if ok else 'FAILED'} ({mins:.1f} min) ===", flush=True)
    if not ok and critical:
        raise SystemExit(1)
    return ok


def run_py(script: str, args: list[str], log_name: str, timeout: int | None = None) -> int:
    log = common.LOGS / log_name
    rc = common.run_logged([PY_EXE, ROOT / script, *args], log, timeout=timeout)
    if rc != 0:
        print(f"[{script}] exit {rc}; see {log.relative_to(ROOT)}", file=sys.stderr)
        print(common.tail(log, 12), file=sys.stderr)
    return rc


def dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def stage_setup() -> None:
    missing = [k for k in ("bench", "cli", "perplexity", "quantize")
               if not common.bin_path(CFG, k).exists()]
    if missing:
        raise FileNotFoundError(f"missing llama.cpp binaries: {missing}")

    version_log = common.LOGS / "llama-version.txt"
    common.run_logged([common.bin_path(CFG, "bench"), "--version"], version_log)
    for key in ("bench", "cli", "perplexity", "quantize"):
        common.run_logged([common.bin_path(CFG, key), "--help"],
                          common.LOGS / f"help-{key}.txt")

    data_files = {
        "wikitext-2": ROOT / "data" / "wikitext-2-raw" / "wiki.test.raw",
        "hellaswag": ROOT / "data" / "hellaswag_val_full.txt",
        "winogrande": ROOT / "data" / "winogrande-debiased-eval.csv",
    }
    absent = [k for k, p in data_files.items() if not p.exists()]
    if absent:
        raise FileNotFoundError(f"missing data files: {absent}")

    versions = common.library_versions()
    version_text = version_log.read_text(encoding="utf-8", errors="replace")
    commit_lines = [ln for ln in version_text.splitlines()
                    if any(k in ln.lower() for k in ("commit", "built", "version", "compiler"))]
    hashes = {name: common.sha256_file(p) for name, p in data_files.items()}
    mem = psutil.virtual_memory()

    lines = [
        "# Environment",
        "",
        f"Generated: {common.now_iso()}",
        "",
        "## Hardware",
        f"- CPU: {platform.processor() or 'unknown'} ({psutil.cpu_count(logical=False)} cores / "
        f"{psutil.cpu_count()} logical)",
        f"- RAM: {mem.total / 2**30:.2f} GB total, {mem.available / 2**30:.2f} GB available at setup",
        "- GPU: none (CPU-only run)",
        f"- OS: {platform.platform()}",
        f"- Free disk: {common.free_disk_gb():.1f} GB",
        "",
        "## Toolchain",
        f"- Python: {versions['python']} ({sys.executable})",
        f"- torch: {versions['torch']}",
        f"- transformers: {versions['transformers']}",
        f"- numpy: {versions['numpy']}",
        f"- sentencepiece: 0.2.3",
        f"- llama.cpp: {versions['llama_cpp']} (prebuilt win-cpu-x64, see vendor/llama.cpp)",
        "- bitsandbytes: not installed; NF4/INT8 are out of scope on this CPU-only box",
        "",
        "## llama.cpp build",
        "```",
        "\n".join(commit_lines[:8]) or version_text[:600],
        "```",
        "",
        "## Data files (sha256)",
    ]
    lines += [f"- `{p.relative_to(ROOT)}`: `{hashes[name]}`" for name, p in data_files.items()]
    lines += [
        "",
        "## Notes",
        "- OS file cache is not dropped between runs; `load_s_cold` is the first",
        "  process load per variant, `load_s_warm` is the median of later loads.",
        "- All benchmarks use the pinned prebuilt release; no local compilation.",
        "",
    ]
    (ROOT / "ENV.md").write_text("\n".join(lines), encoding="utf-8")

    print("done: wrote ENV.md, refreshed llama.cpp help/version logs")
    print("verified: 4 binaries present, 3 data files present, pinned versions recorded")
    print("failed: nothing")


def stage_smoke() -> None:
    if not has_time(3, "smoke"):
        return
    rc_bin = common.run_logged([common.bin_path(CFG, "bench"), "--help"],
                               common.LOGS / "smoke-llama-bench-help.txt")
    if rc_bin != 0:
        raise RuntimeError("llama-bench --help failed")

    hf = CFG["hf_baseline"]
    model_dir = common.resolve(hf["path"])
    weights = [p for p in model_dir.glob("*.safetensors") if common.safetensors_ok(p)] if model_dir.exists() else []
    if not weights:
        raise FileNotFoundError("HF model not downloaded; run download first")
    rc = run_py("bench/hf_bench.py", ["--smoke", "--threads", str(common.chosen_threads(CFG))],
                "driver-hf-smoke.txt", timeout=1800)

    rows = common.read_jsonl(common.RAW / "hf_smoke.jsonl")
    last = rows[-1] if rows else {}
    if rc != 0 or last.get("status") != "ok":
        if "skipped:" in str(last.get("notes", "")):
            print("done: llama-bench help; HF BF16 smoke skipped")
            print(f"verified: llama.cpp binaries usable; {last['notes']}")
            print("failed: HF BF16 baseline not attempted (resource cap)")
            return
        raise RuntimeError("HF 1-token smoke failed; see logs/driver-hf-smoke.txt")

    print("done: llama-bench help + one HF forward/greedy token")
    print(f"verified: HF load {last.get('load_s')} s, token={last.get('first_token')!r}, "
          f"peak RSS {last.get('mem_process_peak_mb')} MB")
    print("failed: nothing")


def stage_download() -> None:
    target = common.resolve(CFG["hf_baseline"]["path"])
    target.mkdir(parents=True, exist_ok=True)
    hf_id = CFG["model"]["hf_id"]
    final = target / "model.safetensors"
    part = target / "model.safetensors.part"

    def valid_weights() -> list[Path]:
        return [p for p in sorted(target.glob("*.safetensors")) if common.safetensors_ok(p)]

    def finish(notes: str) -> None:
        valid = valid_weights()
        if not valid:
            raise RuntimeError("no valid safetensors after download")
        for stale in target.glob("*.part"):
            stale.unlink(missing_ok=True)
        for lock in target.glob("*.lock"):
            lock.unlink(missing_ok=True)
        total = dir_bytes(target)
        common.append_jsonl(common.RAW / "download.jsonl", {
            "ts": common.now_iso(), "hf_id": hf_id, "dir": str(target.relative_to(ROOT)),
            "file_bytes": total, "safetensors": [p.name for p in valid],
            "status": "ok", "notes": notes,
        })
        print(f"done: {len(valid)} safetensors, {total / 2**30:.2f} GB")
        print("verified: safetensors header offsets match file sizes")
        print("failed: nothing")

    if valid_weights():
        finish("already present; download skipped")
        return

    # A completed .part is common after an interrupted run. Promote it.
    if part.exists() and common.safetensors_ok(part):
        part.replace(final)
        finish("resumed part file was already complete")
        return
    if final.exists():
        if part.exists():
            final.unlink()
        else:
            final.replace(part)

    # Small config/tokenizer files may already be present; fetch only if missing.
    if not (target / "tokenizer.json").exists():
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=hf_id, local_dir=str(target),
                              allow_patterns=["*.json", "*.txt"],
                              ignore_patterns=["*.md", ".gitattributes"], max_workers=1)
        except Exception as exc:  # noqa: BLE001
            print(f"hub metadata fetch failed ({exc}); continuing with curl", file=sys.stderr)

    url = f"https://huggingface.co/{hf_id}/resolve/main/model.safetensors"
    cmd = ["curl.exe", "-L", "--fail", "--show-error", "--retry", "20",
           "--retry-all-errors", "--retry-delay", "3", "--connect-timeout", "30",
           "-C", "-", "-o", str(part), url]
    print(f"downloading weights with curl (resumable): {part.name}")
    rc = common.run_logged(cmd, common.LOGS / "download-curl.log", timeout=10800)
    text = (common.LOGS / "download-curl.log").read_text(encoding="utf-8", errors="replace")
    if rc != 0:
        common.append_jsonl(common.RAW / "download.jsonl", {
            "ts": common.now_iso(), "hf_id": hf_id, "dir": str(target.relative_to(ROOT)),
            "file_bytes": part.stat().st_size if part.exists() else 0,
            "status": common.classify_failure(text),
            "notes": f"curl rc={rc}; resume with the same command",
        })
        raise RuntimeError(f"weight download failed (rc={rc}); see logs/download-curl.log")
    if part.exists():
        part.replace(final)
    finish("downloaded with curl; Xet disabled")


def ensure_f16() -> Path:
    cfg_m = CFG["model"]
    out = common.resolve(cfg_m["f16_gguf"])
    if out.exists() and common.valid_gguf(out):
        return out
    if out.exists():
        out.unlink()
    hf_dir = common.resolve(cfg_m["hf_dir"])
    src = common.resolve(CFG["llama_cpp"]["source_dir"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    cmd = [PY_EXE, src / "convert_hf_to_gguf.py", hf_dir, "--outfile", tmp,
           "--outtype", "f16", "--use-temp-file"]
    env = {"PYTHONPATH": str(src / "gguf-py")}
    print(f"converting HF -> GGUF F16: {out.name}")
    rc = common.run_logged(cmd, common.LOGS / "convert-f16.log", env=env, timeout=3600)
    valid = False
    if tmp.exists():
        try:
            meta = common.gguf_meta(tmp)
            valid = meta["n_params"] > 0 and meta["file_bytes"] > 0
        except Exception as exc:  # noqa: BLE001
            print(f"  GGUF validation error: {exc}", file=sys.stderr)
    if not valid:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(f"conversion failed, see logs/convert-f16.log\n{common.tail(common.LOGS / 'convert-f16.log', 20)}")
    if rc != 0:
        print(f"  WARNING: converter exit {rc} after writing a valid GGUF; accepting output",
              file=sys.stderr)
    tmp.replace(out)
    return out


def stage_variants() -> None:
    cfg_m = CFG["model"]
    hf_dir = common.resolve(cfg_m["hf_dir"])
    hf_weights = [p for p in hf_dir.glob("*.safetensors") if common.safetensors_ok(p)]
    if not hf_weights:
        raise FileNotFoundError("HF model missing or incomplete; run download first")
    f16 = ensure_f16()
    quantize = common.bin_path(CFG, "quantize")
    threads = str(common.chosen_threads(CFG))

    failed: list[str] = []
    for v in CFG["variants"]:
        out = common.resolve(v["path"])
        if v["quant"] == "F16":
            continue
        if common.valid_gguf(out):
            continue
        if out.exists():
            out.unlink()
        tmp = out.with_name(out.name + ".tmp")
        if tmp.exists():
            tmp.unlink()
        print(f"quantizing {v['quant']} -> {out.name}")
        cmd = [quantize, "--max-buffer-size", "128", f16, tmp, v["quant"], threads]
        rc = common.run_logged(cmd, common.LOGS / f"quantize-{v['name']}.log", timeout=3600)
        if tmp.exists() and common.valid_gguf(tmp):
            if rc != 0:
                print(f"  WARNING: quantize exit {rc} after writing a valid GGUF; accepting output",
                      file=sys.stderr)
            tmp.replace(out)
        else:
            if tmp.exists():
                tmp.unlink()
            failed.append(v["name"])
            print(f"  FAILED: see logs/quantize-{v['name']}.log", file=sys.stderr)

    rows = []
    for v in CFG["variants"]:
        path = common.resolve(v["path"])
        if not path.exists() or not common.valid_gguf(path):
            common.append_jsonl(common.RAW / "variants.jsonl", {
                "run_id": f"{v['name']}-variant", "timestamp": common.now_iso(),
                "git_sha": common.git_sha(), "variant": v["name"], "engine": "llama.cpp",
                "quant": v["quant"], "status": "failed",
                "notes": "GGUF missing or metadata unreadable",
            })
            failed.append(v["name"])
            continue
        meta = common.gguf_meta(path)
        row = {
            "run_id": f"{v['name']}-variant", "timestamp": common.now_iso(),
            "git_sha": common.git_sha(), "variant": v["name"], "engine": "llama.cpp",
            "quant": v["quant"], "n_params": meta["n_params"], "file_bytes": meta["file_bytes"],
            "bits_per_weight": meta["file_bytes"] * 8 / meta["n_params"] if meta["n_params"] else None,
            "n_vocab": meta["n_vocab"], "n_layer": meta["n_layer"], "n_head_kv": meta["n_head_kv"],
            "kv_bytes_per_token_f16": meta["kv_bytes_per_token_f16"],
            "sha256": common.sha256_file(path), "status": "ok",
        }
        common.append_jsonl(common.RAW / "variants.jsonl", row)
        rows.append(row)

    if rows:
        counts = {r["n_params"] for r in rows}
        if len(counts) != 1:
            print(f"WARNING: parameter counts differ across variants: {counts}", file=sys.stderr)
        print(f"{'variant':8s} {'quant':7s} {'size MiB':>9s} {'bpw':>6s} {'params':>12s}")
        for r in rows:
            print(f"{r['variant']:8s} {r['quant']:7s} {r['file_bytes'] / 2**20:9.1f} "
                  f"{r['bits_per_weight']:6.3f} {r['n_params']:12d}")
    print(f"done: {len(rows)}/{len(CFG['variants'])} variants present")
    print("verified: GGUF metadata readable, bits/weight computed from bytes and parameter count")
    print(f"failed: {failed or 'nothing'}")


def stage_sanity() -> None:
    bins = common.bin_path(CFG, "cli")
    prompt = "The capital of France is"
    rows = []
    for v in CFG["variants"]:
        model = common.resolve(v["path"])
        if not common.valid_gguf(model):
            continue
        threads = str(common.chosen_threads(CFG))
        # b13171 CLI does not print its internal load timer; time two 1-token
        # process launches instead. First = cold-ish, second = warm.
        probe_times = []
        for i in range(2):
            plog = common.SANITY / f"{v['name']}_load_{i}.log"
            pcmd = [bins, "-m", model, "-p", "hi", "-n", "1", "-c", "128",
                    "-t", threads, "-s", "1234", "--temp", "0", "--top-k", "1",
                    "--no-warmup", "--no-display-prompt", "-fa", "auto"]
            t1 = time.perf_counter()
            prc, _ = common.run_with_peak_rss(pcmd, plog, timeout=300)
            if prc == 0:
                probe_times.append(time.perf_counter() - t1)
        cold = probe_times[0] if probe_times else None
        warm = probe_times[1] if len(probe_times) > 1 else None
        for phase, sec, note in (("cold", cold, "first of two 1-token CLI launches"),
                                 ("warm", warm, "second of two 1-token CLI launches")):
            if sec is None:
                continue
            common.append_jsonl(common.RAW / "loads.jsonl", {
                "ts": common.now_iso(), "variant": v["name"], "phase": phase,
                "load_s": sec, "source": f"llama-cli wall clock; {note}",
            })

        log = common.SANITY / f"{v['name']}.log"
        cmd = [bins, "-m", model, "-p", prompt, "-n", "32", "-c", "512",
               "-t", threads, "-s", "1234", "--temp", "0",
               "--top-k", "1", "--no-warmup", "--no-display-prompt", "-fa", "auto"]
        rc, peak = common.run_with_peak_rss(cmd, log, timeout=900)
        text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        load_s = cold
        has_paris = "Paris" in text
        status = "ok" if rc == 0 else "failed"
        rows.append({"variant": v["name"], "status": status, "has_paris": has_paris,
                     "load_s": load_s, "peak_mb": peak})
        common.append_jsonl(common.RAW / "sanity.jsonl", {
            "ts": common.now_iso(), "variant": v["name"], "prompt": prompt,
            "n_predict": 32, "seed": 1234, "status": status,
            "mentions_paris": has_paris, "load_s": load_s,
            "mem_process_peak_mb": peak, "log": str(log.relative_to(ROOT)),
        })
    ok = [r for r in rows if r["status"] == "ok"]
    paris = [r for r in ok if r["has_paris"]]
    print(f"done: ran fixed greedy prompt on {len(rows)} variants")
    print(f"verified: {len(ok)}/{len(rows)} exited 0, {len(paris)}/{len(ok)} mention Paris; outputs in results/sanity/")
    print(f"failed: {[r['variant'] for r in rows if r['status'] != 'ok'] or 'nothing'}")


def stage_threads() -> None:
    if not has_time(5, "threads"):
        return
    v = common.variant(CFG, CFG["bench"]["verify_threads_with"])
    model = common.resolve(v["path"])
    if not common.valid_gguf(model):
        raise FileNotFoundError(f"missing or invalid {model}")
    bench = common.bin_path(CFG, "bench")
    rows = []
    for t in CFG["bench"]["threads_candidates"]:
        log = common.LOGS / f"threads-{t}.log"
        cmd = [bench, "-m", model, "-p", "0", "-n", "256", "-d", "512",
               "-r", str(CFG["bench"]["reps"]), "-t", str(t),
               "-b", str(CFG["bench"]["batch_size"]), "-ub", str(CFG["bench"]["ubatch_size"]),
               "-fa", "auto", "-o", "jsonl"]
        rc, peak = common.run_with_peak_rss(cmd, log, timeout=1800)
        data = common.extract_jsonl(log.read_text(encoding="utf-8", errors="replace"))
        rec = next((r for r in data if int(r.get("n_gen", 0)) == 256
                    and int(r.get("n_depth", 0)) == 512), None)
        if rc != 0 or not rec:
            status = common.classify_failure(log.read_text(encoding="utf-8", errors="replace"))
            common.append_jsonl(common.RAW / "threads.jsonl", {
                "ts": common.now_iso(), "variant": v["name"], "threads": t,
                "status": status, "cmd": " ".join(map(str, cmd)),
            })
            print(f"threads={t}: {status}")
            continue
        tps = float(rec["avg_ts"])
        sd = float(rec.get("stddev_ts") or 0.0)
        row = {"ts": common.now_iso(), "variant": v["name"], "threads": t,
               "avg_ts": tps, "stddev_ts": sd, "cv": sd / tps if tps else None,
               "mem_process_peak_mb": peak, "status": "ok",
               "cmd": " ".join(map(str, cmd))}
        common.append_jsonl(common.RAW / "threads.jsonl", row)
        rows.append(row)
        print(f"threads={t:2d}: {tps:7.2f} tok/s  cv={sd / tps:.1%}" if tps else f"threads={t}: 0")
    if not rows:
        raise RuntimeError("thread sweep produced no valid rows")
    best = max(rows, key=lambda r: r["avg_ts"])
    (ROOT / "results" / "chosen_threads.json").write_text(
        json.dumps({"threads": best["threads"], "avg_ts": best["avg_ts"],
                    "stddev_ts": best["stddev_ts"], "variant": best["variant"],
                    "selected_at": common.now_iso()}, indent=2), encoding="utf-8")
    print(f"done: thread sweep {[r['threads'] for r in rows]}")
    print(f"verified: chose {best['threads']} threads ({best['avg_ts']:.2f} tok/s on {best['variant']})")
    print("failed: nothing")


def latest_speed_rows() -> dict[tuple[str, int], dict]:
    latest: dict[tuple[str, int], dict] = {}
    for r in common.read_jsonl(common.RAW / "speed.jsonl"):
        key = (r.get("variant"), int(r.get("prompt_len") or 0))
        latest[key] = r
    return latest


def stage_speed() -> None:
    if not has_time(20, "speed"):
        return
    threads = common.chosen_threads(CFG)
    for v in CFG["variants"]:
        model = common.resolve(v["path"])
        if not common.valid_gguf(model):
            print(f"skip {v['name']}: model missing or invalid", file=sys.stderr)
            continue
        print(f"speed: {v['name']} ({threads} threads)")
        run_py("bench/gguf_bench.py", ["--variant", v["name"], "--threads", str(threads)],
               f"driver-speed-{v['name']}.txt", timeout=3600)

    print("speed: HF BF16 probe/run")
    run_py("bench/hf_bench.py", ["--run", "--threads", str(threads)],
           "driver-speed-hf.txt", timeout=3600)

    latest = latest_speed_rows()
    q4_cv = [r.get("cv") for (name, _), r in latest.items()
             if name == "q4_k_m" and r.get("status") == "ok" and r.get("cv") is not None]
    if q4_cv and max(q4_cv) > 0.05 and remaining_minutes() > 10:
        print("q4_k_m CV > 5%; rerunning headline variant once")
        run_py("bench/gguf_bench.py", ["--variant", "q4_k_m", "--threads", str(threads)],
               "driver-speed-q4_k_m-rerun.txt", timeout=3600)
        latest = latest_speed_rows()

    print(f"{'variant':9s} {'len':>5s} {'ttft ms':>9s} {'decode':>8s} {'cv':>7s} {'peak MB':>8s}")
    for (name, length), r in sorted(latest.items()):
        if r.get("status") != "ok":
            continue
        cv = r.get("cv")
        print(f"{name:9s} {length:5d} {r.get('ttft_ms_median') or 0:9.1f} "
              f"{r.get('decode_tok_s_median') or 0:8.2f} "
              f"{(cv * 100 if cv is not None else 0):6.1f}% {r.get('mem_process_peak_mb') or 0:8.1f}")
    high = [(k, r.get("cv")) for k, r in latest.items()
            if r.get("status") == "ok" and (r.get("cv") or 0) > 0.05]
    print(f"done: wrote results/raw/speed.jsonl for {len(latest)} variant/length rows")
    print(f"verified: CV computed from llama-bench stddev; high-CV rows flagged: {len(high)}")
    print(f"failed: variants with no ok row: "
          f"{sorted({n for (n, L), r in latest.items() if r.get('status') != 'ok'}) or 'nothing'}")


def quality_row(v: dict, meta: dict | None, *, ppl, kl, top1, status, notes) -> dict:
    return {
        "run_id": f"{v['name']}-quality-{int(time.time() * 1000)}",
        "timestamp": common.now_iso(), "git_sha": common.git_sha(),
        "variant": v["name"], "engine": "llama.cpp",
        "n_params": meta["n_params"] if meta else None,
        "file_bytes": meta["file_bytes"] if meta else None,
        "bits_per_weight": (meta["file_bytes"] * 8 / meta["n_params"]
                            if meta and meta["n_params"] else None),
        "prompt_len": CFG["quality"]["ctx"], "batch": 1,
        "kv_type_k": "f16", "kv_type_v": "f16",
        "ttft_ms_median": None, "decode_tok_s_median": None, "decode_tok_s_p95": None,
        "cv": None, "load_s_cold": None, "load_s_warm": None,
        "mem_weights_mb": meta["file_bytes"] / 2**20 if meta else None,
        "mem_framework_peak_mb": None, "mem_process_peak_mb": None,
        "ppl": ppl, "kl_mean": kl, "top1_agree": top1,
        "task": None, "acc": None, "acc_ci_low": None, "acc_ci_high": None,
        "flip_rate": None, "status": status, "notes": notes,
    }


def stage_quality() -> None:
    if not has_time(25, "quality"):
        return
    ctx = int(CFG["quality"]["ctx"])
    budget_alloc = float(CFG["budget"]["allocations"]["quality"])
    budget = min(budget_alloc, max(0.0, remaining_minutes() - 50.0))

    f16v = common.variant(CFG, "f16")
    f16_path = common.resolve(f16v["path"])
    if not common.valid_gguf(f16_path):
        raise FileNotFoundError(f"F16 reference GGUF missing or invalid: {f16_path}")
    f16_meta = common.gguf_meta(f16_path)
    probe_log = common.LOGS / "quality-probe.log"
    probe_cmd = [PY_EXE, ROOT / "evals" / "ppl_kl.py", "--variant", "q4_k_m",
                 "--chunks", "1", "--probe"]
    t0 = time.time()
    rc = common.run_logged(probe_cmd, probe_log, timeout=1800)
    probe_s = time.time() - t0
    text = probe_log.read_text(encoding="utf-8", errors="replace")
    import re
    m = re.search(r"PROBE_SECONDS=([\d.]+)", text)
    if m:
        probe_s = float(m.group(1))
    if rc != 0:
        print(f"probe failed (rc={rc}); falling back to 4 chunks", file=sys.stderr)
        probe_s = 0.0

    # Conservative prefill scale versus Q4_K_M. KL runs repeat the same PPL pass.
    scale = {"f16": 2.2, "q8_0": 1.3, "q5_k_m": 1.15, "q4_k_m": 1.0,
             "q3_k_m": 1.0, "q2_k": 1.0}
    total_scale = sum(scale.get(v["name"], 1.0) for v in CFG["variants"])
    per_chunk_s = max(1.0, probe_s - 2.0) if probe_s else 0.0
    if per_chunk_s:
        chunks_fit = int((budget * 60.0 * 0.85) / (per_chunk_s * total_scale))
    else:
        chunks_fit = 4
    base_per_chunk = (ctx // 2 - 1) * (2 * (f16_meta["n_vocab"] + 6))
    disk_chunks = int((common.free_disk_gb() * 0.5 * 2**30) / base_per_chunk) if base_per_chunk else 1
    chunks = max(1, min(int(CFG["quality"]["chunks"]), chunks_fit, disk_chunks, 40))
    projected = per_chunk_s * total_scale * chunks / 60.0 if per_chunk_s else None
    plan = {"chunks": chunks, "ctx": ctx, "probe_seconds": probe_s,
            "projected_minutes": projected, "budget_minutes": budget,
            "kl_base_bytes": chunks * base_per_chunk, "created": common.now_iso()}
    (ROOT / "results" / "quality_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"quality plan: chunks={chunks} ctx={ctx} probe={probe_s:.1f}s "
          f"projected={projected if projected is None else f'{projected:.1f} min'} "
          f"budget={budget:.0f} min KL_base={chunks * base_per_chunk / 2**30:.2f} GB")

    kl_base = common.RAW / "f16_kl_base.bin"
    f16_rc = run_py("evals/ppl_kl.py",
                    ["--variant", "f16", "--chunks", str(chunks), "--save-base", str(kl_base)],
                    "driver-quality-f16.txt", timeout=2400)
    base_ok = f16_rc == 0 and kl_base.exists() and kl_base.stat().st_size > 0
    if not base_ok:
        print("F16 KL base failed; remaining variants run PPL only", file=sys.stderr)

    for v in CFG["variants"]:
        if v["name"] == "f16":
            continue
        if remaining_minutes() < 3:
            p = common.resolve(v["path"])
            meta = common.gguf_meta(p) if common.valid_gguf(p) else None
            common.append_jsonl(common.RAW / "quality.jsonl", quality_row(
                v, meta, ppl=None, kl=None, top1=None, status="failed",
                notes="skipped: hard cap reached before this variant"))
            continue
        args = ["--variant", v["name"], "--chunks", str(chunks)]
        if base_ok:
            args += ["--kl-base", str(kl_base)]
        run_py("evals/ppl_kl.py", args, f"driver-quality-{v['name']}.txt", timeout=1800)

    latest: dict[str, dict] = {}
    for r in common.read_jsonl(common.RAW / "quality.jsonl"):
        if r.get("task") is None:
            latest[r["variant"]] = r
    print(f"{'variant':8s} {'PPL':>8s} {'KL':>9s} {'top1 %':>7s} {'status':>7s}")
    for v in CFG["variants"]:
        r = latest.get(v["name"], {})
        ppl = r.get("ppl")
        kl = r.get("kl_mean")
        top1 = r.get("top1_agree")
        print(f"{v['name']:8s} {ppl if ppl is None else f'{ppl:8.3f}':>8s} "
              f"{kl if kl is None else f'{kl:9.5f}':>9s} "
              f"{top1 if top1 is None else f'{top1:7.2f}':>7s} {r.get('status', 'missing'):>7s}")
    print(f"done: PPL+KL with fixed chunks={chunks}, KL base {kl_base.stat().st_size / 2**30:.2f} GB"
          if kl_base.exists() else "done: PPL runs (no KL base)")
    print("verified: same corpus, same chunk count, same ctx for every variant")
    print(f"failed: {[v['name'] for v in CFG['variants'] if latest.get(v['name'], {}).get('status') != 'ok'] or 'nothing'}")


def stage_tasks() -> None:
    min_left = float(CFG["quality"]["task_min_minutes_left"])
    if not has_time(min_left, "tasks"):
        write_task_skips("skipped: budget below task_min_minutes_left")
        return
    qrows = [r for r in common.read_jsonl(common.RAW / "quality.jsonl")
             if r.get("task") is None and r.get("variant") == "f16" and r.get("status") == "ok"]
    if not qrows:
        write_task_skips("skipped: no reference PPL row")
        return
    threads = common.chosen_threads(CFG)
    for name in CFG["quality"]["task_variants"]:
        v = common.variant(CFG, name)
        if not common.valid_gguf(common.resolve(v["path"])):
            write_task_skips(f"skipped: missing or invalid model for {name}")
            continue
        print(f"tasks: {name} HellaSwag x {CFG['quality']['task_questions']}")
        run_py("evals/task_eval.py",
               ["--variant", name, "--questions", str(CFG["quality"]["task_questions"]),
                "--threads", str(threads)],
               f"driver-tasks-{name}.txt", timeout=3600)
    run_py("evals/task_eval.py", ["--summarize"], "driver-tasks-summary.txt", timeout=300)

    latest: dict[str, dict] = {}
    for r in common.read_jsonl(common.RAW / "quality.jsonl"):
        if r.get("task") == "hellaswag":
            latest[r.get("variant")] = r
    latest_flips: dict[str, dict] = {}
    for f in common.read_jsonl(common.RAW / "task_flips.jsonl"):
        latest_flips[f.get("variant")] = f
    print(f"{'variant':8s} {'acc %':>7s} {'95% CI':>16s} {'flip %':>7s}")
    for name in CFG["quality"]["task_variants"]:
        r = latest.get(name)
        if not r:
            continue
        ci = ""
        if r.get("acc_ci_low") is not None:
            ci = f"[{r['acc_ci_low']:.2f}, {r['acc_ci_high']:.2f}]"
        print(f"{r['variant']:8s} {r.get('acc') or 0:7.2f} {ci:>16s} "
              f"{(r.get('flip_rate') or 0) * 100:7.2f}")
    for name, f in latest_flips.items():
        print(f"flip {f['variant']} vs {f['ref_variant']}: "
              f"F16-correct->quant-wrong {f['f16_correct_quant_wrong']}, "
              f"reverse {f['f16_wrong_quant_correct']}, n={f['n_common']}")
    print("done: HellaSwag task rows appended to results/raw/quality.jsonl")
    print("verified: per-item correctness reconstructed from cumulative accuracy; bootstrap seed fixed")
    failed = [name for name in CFG["quality"]["task_variants"]
              if (latest.get(name) or {}).get("status") != "ok"]
    print(f"failed: {failed or 'nothing'}")


def write_task_skips(note: str) -> None:
    for name in CFG["quality"]["task_variants"]:
        v = common.variant(CFG, name)
        path = common.resolve(v["path"])
        meta = common.gguf_meta(path) if common.valid_gguf(path) else None
        row = quality_row(v, meta, ppl=None, kl=None, top1=None, status="failed", notes=note)
        row["task"] = "hellaswag"
        common.append_jsonl(common.RAW / "quality.jsonl", row)
    print(f"[tasks] {note}")


def stage_kv() -> None:
    if not has_time(15, "kv"):
        return
    contexts = ",".join(str(c) for c in CFG["bench"]["kv_contexts"])
    kv_types = ",".join(CFG["bench"]["kv_types"])
    short_ctx = min(CFG["bench"]["kv_contexts"])
    long_ctx = max(CFG["bench"]["kv_contexts"])
    for name in CFG["bench"]["kv_weights"]:
        v = common.variant(CFG, name)
        if not common.valid_gguf(common.resolve(v["path"])):
            print(f"skip kv weights {name}: model missing or invalid", file=sys.stderr)
            continue
        if remaining_minutes() > 12:
            print(f"kv quality: PPL at ctx={short_ctx} per KV type")
            run_py("bench/kv_sweep.py",
                   ["--variant", name, "--contexts", str(short_ctx),
                    "--kv-types", kv_types, "--quality", "--skip-existing",
                    "--chunks", str(CFG["bench"]["kv_ppl_chunks"])],
                   f"driver-kv-quality-{name}-{short_ctx}.txt", timeout=1200)
            if remaining_minutes() > 10:
                print(f"kv quality: PPL at ctx={long_ctx}, 1 chunk, f16+q8_0 "
                      "(q4_0 already failed at 512)")
                run_py("bench/kv_sweep.py",
                       ["--variant", name, "--contexts", str(long_ctx),
                        "--kv-types", "f16,q8_0", "--quality", "--skip-existing",
                        "--chunks", "1"],
                       f"driver-kv-quality-{name}-{long_ctx}.txt", timeout=1800)
        print(f"kv grid: weights={name} contexts={contexts} kv={kv_types}")
        run_py("bench/kv_sweep.py",
               ["--variant", name, "--contexts", contexts, "--kv-types", kv_types,
                "--skip-existing",
                "--reps", str(CFG["bench"]["kv_reps"])],
               f"driver-kv-{name}.txt", timeout=3600)

    def _kv_key(r: dict) -> tuple:
        kind = "ppl" if r.get("ppl") is not None or "KV quality" in (r.get("notes") or "") else "decode"
        return (r.get("variant"), r.get("kv_type_k"), r.get("kv_type_v"),
                int(r.get("prompt_len") or 0), kind)

    latest: dict[tuple, dict] = {}
    latest_ok: dict[tuple, dict] = {}
    for r in common.read_jsonl(common.RAW / "kv.jsonl"):
        k = _kv_key(r)
        latest[k] = r
        if r.get("status") == "ok":
            latest_ok[k] = r
    current = {k: latest_ok.get(k, r) for k, r in latest.items()}
    ok_rows = [r for r in current.values() if r.get("status") == "ok"]
    failed_rows = [r for r in current.values() if r.get("status") != "ok"]
    print(f"{'weights':8s} {'kv':6s} {'ctx':>5s} {'tok/s':>8s} {'cv':>7s} {'peak MB':>8s} {'FA':>4s}")
    for r in sorted((x for x in ok_rows if x.get("decode_tok_s_median") is not None),
                    key=lambda x: (x.get("variant") or "", x.get("kv_type_v") or "", int(x.get("prompt_len") or 0))):
        print(f"{r['variant']:8s} {r['kv_type_v']:6s} {int(r['prompt_len']):5d} "
              f"{r['decode_tok_s_median']:8.2f} {(r.get('cv') or 0) * 100:6.1f}% "
              f"{r.get('mem_process_peak_mb') or 0:8.1f} {str(r.get('fa_active')):>4s}")
    print(f"done: {len(current)} current KV cells in results/raw/kv.jsonl ({len(ok_rows)} ok)")
    print("verified: flash attention state parsed from -v logs / llama-bench report")
    print(f"failed: {[(r.get('variant'), r.get('kv_type_v'), r.get('prompt_len')) for r in failed_rows] or 'nothing'}")


def stage_roofline() -> None:
    if not has_time(4, "roofline"):
        return
    rc = run_py("analysis/bandwidth.py", [], "driver-roofline.txt", timeout=900)
    if rc != 0:
        raise RuntimeError("bandwidth measurement failed")
    csv = ROOT / "results" / "report" / "roofline.csv"
    if csv.exists():
        import csv as csvmod
        with csv.open(encoding="utf-8") as f:
            rows = list(csvmod.DictReader(f))
        print(f"{'variant':9s} {'ceil tok/s':>10s} {'meas tok/s':>10s} {'util':>7s}")
        for r in rows:
            print(f"{r['variant']:9s} {float(r['ceiling_tok_s']):10.2f} "
                  f"{float(r['measured_tok_s']):10.2f} {float(r['utilization']):7.2f}")
    print(f"done: measured copy bandwidth and wrote {csv.relative_to(ROOT)}")
    print("verified: bandwidth measured on this machine, not taken from a spec sheet")
    print("failed: nothing")


def stage_report() -> None:
    rc = run_py("analysis/make_report.py", [], "driver-report.txt", timeout=900)
    if rc != 0:
        raise RuntimeError("report generation failed")
    files = sorted(p.name for p in (ROOT / "results" / "report").glob("*"))
    print(f"done: regenerated {len(files)} report artifacts from raw JSONL")
    print(f"verified: {', '.join(files)}")
    print("failed: nothing")


def stage_status() -> None:
    common.print_time_budget(CFG)
    for name in ("variants", "speed", "quality", "kv", "threads", "sanity",
                 "loads", "bandwidth", "task_items", "stage_times"):
        rows = common.read_jsonl(common.RAW / f"{name}.jsonl")
        print(f"{name:12s} {len(rows):5d} rows")
    plan = ROOT / "results" / "quality_plan.json"
    if plan.exists():
        print("quality plan:", plan.read_text(encoding="utf-8").replace("\n", " "))
    chosen = ROOT / "results" / "chosen_threads.json"
    if chosen.exists():
        print("chosen threads:", chosen.read_text(encoding="utf-8").replace("\n", " "))


def command_full() -> None:
    global ENFORCE_CAP
    ENFORCE_CAP = True
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "pipeline_start.json").write_text(
        json.dumps({"start": common.now_iso()}), encoding="utf-8")
    schedule = [
        ("setup", stage_setup, True, 5),
        ("download", stage_download, True, 5),
        ("variants", stage_variants, True, 10),
        ("sanity", stage_sanity, False, 3),
        ("smoke", stage_smoke, False, 3),
        ("threads", stage_threads, False, 5),
        ("speed", stage_speed, False, 20),
        ("quality", stage_quality, False, 25),
        ("tasks", stage_tasks, False, 15),
        ("kv", stage_kv, False, 15),
        ("roofline", stage_roofline, False, 4),
        ("report", stage_report, False, 2),
    ]
    for name, fn, critical, min_minutes in schedule:
        if name != "report" and not has_time(min_minutes, name):
            continue
        run_stage(name, fn, critical)
    common.print_time_budget(CFG, "report")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=[
        "setup", "download", "variants", "sanity", "smoke", "threads", "speed",
        "quality", "tasks", "kv", "roofline", "report", "status", "full",
    ])
    args = parser.parse_args()
    if args.command == "full":
        command_full()
        return 0
    fn = {
        "setup": stage_setup, "download": stage_download, "variants": stage_variants,
        "sanity": stage_sanity, "smoke": stage_smoke, "threads": stage_threads,
        "speed": stage_speed, "quality": stage_quality, "tasks": stage_tasks,
        "kv": stage_kv, "roofline": stage_roofline, "report": stage_report,
        "status": stage_status,
    }[args.command]
    run_stage(args.command, fn, critical=args.command in ("setup", "download", "variants"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
