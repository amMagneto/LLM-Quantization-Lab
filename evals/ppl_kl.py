"""Perplexity and KL divergence for one GGUF variant (fresh process).

The F16 run saves the logits base file. Every other variant runs with
--kl-divergence against that file. Both modes use identical corpus, context
size, batch settings and chunk count.

Standalone:
    python evals/ppl_kl.py --variant f16 --chunks 10 --save-base results/raw/f16_kl_base.bin
    python evals/ppl_kl.py --variant q5_k_m --chunks 10 --kl-base results/raw/f16_kl_base.bin
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import common  # noqa: E402


def parse_kl_table_ppl(text: str) -> float | None:
    # KL mode prints cumulative PPL per chunk; the last row is the final value.
    vals = re.findall(r"^\s*\d+\s+([\d.]+)\s*(?:\u00b1|\+/-)", text, re.MULTILINE)
    return float(vals[-1]) if vals else None


def main() -> int:
    cfg = common.load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True)
    p.add_argument("--chunks", type=int, default=int(cfg["quality"]["chunks"]))
    p.add_argument("--ctx", type=int, default=int(cfg["quality"]["ctx"]))
    p.add_argument("--threads", type=int, default=common.chosen_threads(cfg))
    p.add_argument("--kl-base", default=None, help="base logits file from the F16 run")
    p.add_argument("--save-base", default=None, help="write F16 logits to this file")
    p.add_argument("--probe", action="store_true", help="time one chunk, do not write a row")
    p.add_argument("--out", default="results/raw/quality.jsonl")
    args = p.parse_args()

    v = common.variant(cfg, args.variant)
    model = common.resolve(v["path"])
    if not common.valid_gguf(model):
        print(f"ERROR: missing or invalid model {model}", file=sys.stderr)
        return 2
    meta = common.gguf_meta(model)
    corpus = ROOT / "data" / "wikitext-2-raw" / "wiki.test.raw"
    if not corpus.exists():
        print(f"ERROR: missing corpus {corpus}", file=sys.stderr)
        return 2

    tag = "probe" if args.probe else ("kl" if args.kl_base else "ppl")
    log = common.LOGS / "quality" / f"{v['name']}_{tag}_c{args.chunks}.log"
    cmd = [common.bin_path(cfg, "perplexity"),
           "-m", model, "-f", corpus,
           "-c", str(args.ctx), "-b", str(max(2048, args.ctx)), "-ub", "512",
           "-t", str(args.threads), "--chunks", str(args.chunks),
           "--no-warmup", "-fa", "auto"]
    if args.save_base:
        cmd += ["--kl-divergence-base", common.resolve(args.save_base)]
    if args.kl_base:
        cmd += ["--kl-divergence", "--kl-divergence-base", common.resolve(args.kl_base)]

    t0 = time.time()
    rc, peak = common.run_with_peak_rss(cmd, log, timeout=7200)
    elapsed = time.time() - t0
    text = log.read_text(encoding="utf-8", errors="replace")
    ppl = common.parse_ppl(text)
    kl_mean, top1 = common.parse_kl(text)
    if ppl is None and args.kl_base:
        ppl = parse_kl_table_ppl(text)
    status = "ok" if rc == 0 and ppl is not None else common.classify_failure(text)

    if args.probe:
        print(f"probe: chunks={args.chunks} ctx={args.ctx} rc={rc} "
              f"ppl={ppl} elapsed={elapsed:.1f}s peak={peak:.0f}MB")
        print(f"PROBE_SECONDS={elapsed:.3f}")
        return 0 if status == "ok" else 1

    notes = [f"chunks={args.chunks}", f"ctx={args.ctx}",
             "corpus=data/wikitext-2-raw/wiki.test.raw", "deterministic eval, no sampling"]
    if args.save_base:
        base = common.resolve(args.save_base)
        size = base.stat().st_size if base.exists() else 0
        notes.append(f"saved KL base {base.name} ({size / 2**30:.2f} GB)")
        kl_mean, top1 = 0.0, 100.0
        notes.append("reference run: KL vs itself is zero by construction")
    if args.kl_base:
        notes.append(f"KL vs {Path(args.kl_base).name}")
    if status != "ok":
        notes.append(f"rc={rc}; see {log.relative_to(ROOT)}")

    row = {
        "run_id": f"{v['name']}-quality-{int(time.time() * 1000)}",
        "timestamp": common.now_iso(), "git_sha": common.git_sha(),
        "variant": v["name"], "engine": "llama.cpp",
        "n_params": meta["n_params"], "file_bytes": meta["file_bytes"],
        "bits_per_weight": meta["file_bytes"] * 8 / meta["n_params"] if meta["n_params"] else None,
        "prompt_len": args.ctx, "batch": 1,
        "kv_type_k": "f16", "kv_type_v": "f16",
        "ttft_ms_median": None, "decode_tok_s_median": None, "decode_tok_s_p95": None,
        "cv": None, "load_s_cold": None, "load_s_warm": None,
        "mem_weights_mb": meta["file_bytes"] / 2**20,
        "mem_framework_peak_mb": None, "mem_process_peak_mb": peak,
        "ppl": ppl, "kl_mean": kl_mean, "top1_agree": top1,
        "task": None, "acc": None, "acc_ci_low": None, "acc_ci_high": None,
        "flip_rate": None, "status": status,
        "cmd": " ".join(map(str, cmd)), "versions": common.library_versions(),
        "notes": "; ".join(notes),
    }
    common.append_jsonl(args.out, row)
    print(f"{v['name']:8s} ppl={ppl} kl={kl_mean} top1={top1} status={status} "
          f"({elapsed / 60:.1f} min, peak {peak:.0f} MB)")
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
