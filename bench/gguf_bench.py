"""GGUF speed benchmark for one variant, wrapping llama-bench.

Standalone: python bench/gguf_bench.py --variant q4_k_m

Prompt processing (pp) is measured with -p L -n 0. Decode is measured with
-p 0 -n 256 -d L, so generation starts from a KV cache of depth L. This
matches the blueprint's "TTFT at prompt length L, decode 256 tokens".
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import common


def parse_args() -> argparse.Namespace:
    cfg = common.load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True)
    p.add_argument("--threads", type=int, default=common.chosen_threads(cfg))
    p.add_argument("--prompt-lens", default=",".join(map(str, cfg["bench"]["prompt_lens"])))
    p.add_argument("--decode-tokens", type=int, default=cfg["bench"]["decode_tokens"])
    p.add_argument("--reps", type=int, default=cfg["bench"]["reps"])
    p.add_argument("--out", default="results/raw/speed.jsonl")
    p.add_argument("--skip-load-probe", action="store_true")
    return p.parse_args()


def cold_load_s(variant_name: str) -> float | None:
    cold = None
    for row in common.read_jsonl(common.RAW / "loads.jsonl"):
        if row.get("variant") == variant_name and row.get("phase") == "cold":
            if row.get("load_s") is not None:
                cold = float(row["load_s"])
    return cold


def probe_warm_load(cli: Path, model: Path, threads: int, log_file: Path) -> float | None:
    """Run llama-cli twice; parse llama.cpp's internal model load time."""
    times: list[float] = []
    for i in range(2):
        cmd = [cli, "-m", model, "-p", "hello", "-n", "1", "-t", str(threads),
               "--no-warmup", "-s", "1234", "--temp", "0"]
        common.run_logged(cmd, log_file.with_name(log_file.stem + f"_{i}.txt"), timeout=600)
        t = common.parse_load_time(common.tail(log_file.with_name(log_file.stem + f"_{i}.txt"), 200))
        if t is not None:
            times.append(t)
    return sorted(times)[len(times) // 2] if times else None


def make_row(cfg: dict, v: dict, meta: dict, prompt_len: int, *, ttft_ms, tps, p95, cv,
             cold, warm, peak_mb, status: str, cmd: str, notes: str = "") -> dict:
    return {
        "run_id": f"{v['name']}-speed-{int(time.time() * 1000)}-{prompt_len}",
        "timestamp": common.now_iso(),
        "git_sha": common.git_sha(),
        "variant": v["name"],
        "engine": "llama.cpp",
        "n_params": meta["n_params"],
        "file_bytes": meta["file_bytes"],
        "bits_per_weight": meta["file_bytes"] * 8 / meta["n_params"] if meta["n_params"] else None,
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
        "mem_weights_mb": meta["file_bytes"] / 2**20,
        "mem_framework_peak_mb": None,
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
        "cmd": cmd,
        "versions": common.library_versions(),
        "notes": notes,
    }


def main() -> int:
    args = parse_args()
    cfg = common.load_config()
    v = common.variant(cfg, args.variant)
    model = common.resolve(v["path"])
    prompt_lens = [int(x) for x in args.prompt_lens.split(",") if x.strip()]

    if not common.valid_gguf(model):
        print(f"ERROR: missing or invalid GGUF {model}", file=sys.stderr)
        return 2

    meta = common.gguf_meta(model)
    bench = common.bin_path(cfg, "bench")
    cli = common.bin_path(cfg, "cli")
    log_dir = common.LOGS / "speed"
    log_dir.mkdir(parents=True, exist_ok=True)

    cmd_pp = [bench, "-m", model, "-p", ",".join(map(str, prompt_lens)), "-n", "0",
              "-r", str(args.reps), "-t", str(args.threads),
              "-b", str(cfg["bench"]["batch_size"]), "-ub", str(cfg["bench"]["ubatch_size"]),
              "-fa", "auto", "-o", "jsonl"]
    cmd_tg = [bench, "-m", model, "-p", "0", "-n", str(args.decode_tokens),
              "-d", ",".join(map(str, prompt_lens)),
              "-r", str(args.reps), "-t", str(args.threads),
              "-b", str(cfg["bench"]["batch_size"]), "-ub", str(cfg["bench"]["ubatch_size"]),
              "-fa", "auto", "-o", "jsonl"]

    peak = 0.0
    rc_pp, peak_pp = common.run_with_peak_rss(cmd_pp, log_dir / f"{v['name']}_pp.log",
                                              timeout=1800)
    peak = max(peak, peak_pp)
    rc_tg, peak_tg = common.run_with_peak_rss(cmd_tg, log_dir / f"{v['name']}_tg.log",
                                              timeout=1800)
    peak = max(peak, peak_tg)

    rows_pp = common.extract_jsonl((log_dir / f"{v['name']}_pp.log").read_text(encoding="utf-8", errors="replace"))
    rows_tg = common.extract_jsonl((log_dir / f"{v['name']}_tg.log").read_text(encoding="utf-8", errors="replace"))

    warm = None
    if not args.skip_load_probe:
        warm = probe_warm_load(cli, model, args.threads, log_dir / f"{v['name']}_load.txt")
        if warm is not None:
            common.append_jsonl(common.RAW / "loads.jsonl", {
                "ts": common.now_iso(), "variant": v["name"], "phase": "warm",
                "load_s": warm, "source": "llama-cli",
            })
    cold = cold_load_s(v["name"])
    cmd_str = " ; ".join(" ".join(map(str, c)) for c in (cmd_pp, cmd_tg))

    def pp_for(length: int) -> dict | None:
        for r in rows_pp:
            if int(r.get("n_prompt", 0)) == length and int(r.get("n_gen", 0)) == 0:
                return r
        return None

    def tg_for(length: int) -> dict | None:
        for r in rows_tg:
            if int(r.get("n_gen", 0)) == args.decode_tokens and int(r.get("n_depth", 0)) == length:
                return r
        return None

    def robust_ts(rec: dict | None) -> tuple[float | None, float | None]:
        """Median and stdev from per-rep samples; fall back to the summary."""
        if not rec:
            return None, None
        samples = [float(x) for x in rec.get("samples_ts") or [] if float(x) > 0]
        if samples:
            samples.sort()
            n = len(samples)
            med = samples[n // 2] if n % 2 else 0.5 * (samples[n // 2 - 1] + samples[n // 2])
            if n > 1:
                mean = sum(samples) / n
                sd = (sum((x - mean) ** 2 for x in samples) / (n - 1)) ** 0.5
            else:
                sd = 0.0
            return med, sd
        if rec.get("avg_ts"):
            return float(rec["avg_ts"]), float(rec.get("stddev_ts") or 0.0)
        return None, None

    written = 0
    for length in prompt_lens:
        pp = pp_for(length)
        tg = tg_for(length)
        pp_ts, _ = robust_ts(pp)
        ttft_ms = 1000.0 * length / pp_ts if pp_ts else None

        tps = p95 = cv = None
        tps, sd = robust_ts(tg)
        if tps:
            sd = sd or 0.0
            cv = sd / tps if tps else None
            p95 = tps + 1.645 * sd

        status = "ok" if tg else "failed"
        notes = ""
        if rc_pp != 0:
            notes += "pp command failed; "
        if rc_tg != 0:
            notes += "tg command failed; "
        if not tg:
            notes += "no tg row; "
        if common.tail(log_dir / f"{v['name']}_tg.log", 5):
            pass

        common.append_jsonl(args.out, make_row(
            cfg, v, meta, length,
            ttft_ms=ttft_ms, tps=tps, p95=p95, cv=cv,
            cold=cold, warm=warm, peak_mb=peak,
            status=status, cmd=cmd_str, notes=notes.strip(),
        ))
        written += 1
        cvs = f"{cv:.1%}" if cv is not None else "n/a"
        print(f"{v['name']:8s} len={length:4d} ttft={ttft_ms} ms decode={tps} tok/s cv={cvs}")

    if written == 0:
        common.append_jsonl(args.out, make_row(
            cfg, v, meta, 0, ttft_ms=None, tps=None, p95=None, cv=None,
            cold=cold, warm=warm, peak_mb=peak,
            status="failed", cmd=cmd_str,
            notes="no rows produced; see logs/speed",
        ))
    return 0 if all((tg_for(L) is not None) for L in prompt_lens) else 1


if __name__ == "__main__":
    raise SystemExit(main())
