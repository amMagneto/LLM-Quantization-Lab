"""KV cache grid for one weights variant.

Decode is measured with llama-bench at a fixed depth (KV cache filled to the
requested context before timed generation). KV quality is perplexity at the
longest context. Flash attention state is parsed from llama.cpp's own log
lines, because quantized V must not silently run on a fallback path.

Standalone:
    python bench/kv_sweep.py --variant f16 --contexts 512,4096 --kv-types f16,q8_0,q4_0
    python bench/kv_sweep.py --variant f16 --contexts 4096 --kv-types f16,q8_0,q4_0 --quality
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


def fa_state(text: str) -> bool | None:
    """Read Flash Attention state from llama.cpp's own log lines.

    llama-perplexity with -v prints ``llama_context: flash_attn = enabled``
    and the graph contains FLASH_ATTN_EXT nodes. llama-bench does not print
    context logs, so decode_grid also consults its JSON ``flash_attn`` field.
    """
    if re.search(r"flash_attn\s*=\s*enabled", text):
        return True
    if re.search(r"flash_attn\s*=\s*disabled", text):
        return False
    if "FLASH_ATTN_EXT" in text:
        return True
    if "quantized V cache requires flash_attn" in text:
        return False
    if "Flash Attention not supported, set to disabled" in text:
        return False
    if "enabling flash_attn since it is required for quantized V cache" in text:
        return True
    if "Flash Attention enabled" in text:
        return True
    return None


def broken_kv_ppl(variant: str, kv: str) -> float | None:
    """Return a previously measured implausible KV PPL for this pair, if any.

    q4_0 V on this CPU build produces collapsed PPL even with explicit FA.
    Decode throughput for such a cell is measurable but not a valid result.
    """
    worst = None
    for r in common.read_jsonl(common.RAW / "kv.jsonl"):
        if r.get("variant") != variant or r.get("kv_type_v") != kv:
            continue
        ppl = r.get("ppl")
        if ppl is not None and float(ppl) > 100.0:
            worst = max(worst or 0.0, float(ppl))
    return worst


def _kv_kind(row: dict) -> str:
    notes = row.get("notes") or ""
    return "ppl" if row.get("ppl") is not None or "KV quality" in notes else "decode"


def latest_kv_row(variant: str, kv: str, ctx: int, kind: str, out: str) -> dict | None:
    latest = None
    for r in common.read_jsonl(out):
        if r.get("variant") != variant or r.get("kv_type_v") != kv:
            continue
        if int(r.get("prompt_len") or 0) != ctx or _kv_kind(r) != kind:
            continue
        latest = r
    return latest


def cell_completed(variant: str, kv: str, ctx: int, kind: str, out: str) -> bool:
    """True when an explicit-FA row already settles this cell.

    Successful rows are complete. Failed rows are complete only when the
    failure is the established q4_0 numerical collapse; older auto-FA
    rejections are not treated as completion evidence.
    """
    r = latest_kv_row(variant, kv, ctx, kind, out)
    if r is None:
        return False
    cmd = r.get("cmd") or ""
    notes = r.get("notes") or ""
    if "-fa on" not in cmd and "explicit -fa on" not in notes:
        return False
    if r.get("status") == "ok":
        return True
    return "implausible KV PPL" in notes or "numerically broken" in notes


def load_times(variant: str) -> tuple[float | None, float | None]:
    cold = warm = None
    for r in common.read_jsonl(common.RAW / "loads.jsonl"):
        if r.get("variant") != variant or r.get("load_s") is None:
            continue
        if r.get("phase") == "cold":
            cold = float(r["load_s"])
        elif r.get("phase") == "warm":
            warm = float(r["load_s"])
    return cold, warm


def base_row(cfg: dict, v: dict, meta: dict, ctx: int, kv: str, status: str,
             cmd: list, peak: float, notes: str) -> dict:
    cold, warm = load_times(v["name"])
    return {
        "run_id": f"{v['name']}-kv-{kv}-{ctx}-{int(time.time() * 1000)}",
        "timestamp": common.now_iso(), "git_sha": common.git_sha(),
        "variant": v["name"], "engine": "llama.cpp",
        "n_params": meta["n_params"], "file_bytes": meta["file_bytes"],
        "bits_per_weight": meta["file_bytes"] * 8 / meta["n_params"] if meta["n_params"] else None,
        "prompt_len": ctx, "batch": 1, "kv_type_k": kv, "kv_type_v": kv,
        "ttft_ms_median": None, "decode_tok_s_median": None,
        "decode_tok_s_p95": None, "cv": None,
        "load_s_cold": cold, "load_s_warm": warm,
        "mem_weights_mb": meta["file_bytes"] / 2**20,
        "mem_framework_peak_mb": None, "mem_process_peak_mb": peak,
        "ppl": None, "kl_mean": None, "top1_agree": None,
        "task": None, "acc": None, "acc_ci_low": None, "acc_ci_high": None,
        "flip_rate": None, "status": status,
        "cmd": " ".join(map(str, cmd)), "versions": common.library_versions(),
        "notes": notes,
    }


def decode_grid(cfg: dict, v: dict, meta: dict, contexts: list[int], kv_types: list[str],
                reps: int, threads: int, out: str, skip_existing: bool = False) -> None:
    bench = common.bin_path(cfg, "bench")
    n_gen = int(cfg["bench"].get("kv_decode_tokens", cfg["bench"]["decode_tokens"]))
    for kv in kv_types:
        for ctx in contexts:
            if skip_existing and cell_completed(v["name"], kv, ctx, "decode", out):
                print(f"{v['name']:8s} kv={kv:6s} ctx={ctx:5d} decode skipped (already completed)")
                continue
            log = common.LOGS / "kv" / f"{v['name']}_{kv}_{ctx}_decode.log"
            cmd = [bench, "-m", common.resolve(v["path"]),
                   "-p", "0", "-n", str(n_gen), "-d", str(ctx),
                   "-r", str(reps), "-t", str(threads),
                   "-b", str(cfg["bench"]["batch_size"]),
                   "-ub", str(cfg["bench"]["ubatch_size"]),
                   "-ctk", kv, "-ctv", kv, "-fa", "on", "-o", "jsonl"]
            rc, peak = common.run_with_peak_rss(cmd, log, timeout=3600)
            text = log.read_text(encoding="utf-8", errors="replace")
            data = common.extract_jsonl(text)
            rec = next((r for r in data if int(r.get("n_gen", 0)) == n_gen
                        and int(r.get("n_depth", 0)) == ctx), None)
            active = fa_state(text)
            if active is None and rec is not None:
                reported = rec.get("flash_attn")
                if reported == 1:
                    active = True
                elif reported == 0:
                    active = False
            status = "ok" if rc == 0 and rec else common.classify_failure(text)
            notes = [f"reps={reps}", f"depth={ctx}", "llama-bench clears/restores KV per rep",
                     "explicit -fa on", f"flash_attention_active={active}"]
            tps = sd = None
            if rec is not None:
                tps = float(rec["avg_ts"])
                sd = float(rec.get("stddev_ts") or 0.0)
            if kv != "f16" and active is not True and status == "ok":
                status = "failed"
                notes.append("quantized V without verified flash attention")
            bad = broken_kv_ppl(v["name"], kv) if status == "ok" and kv != "f16" else None
            if bad is not None:
                status = "failed"
                notes.append(f"quantized V numerically broken: KV PPL {bad:.1f} (>100)")
            if status != "ok":
                notes.append(f"rc={rc}; see {log.relative_to(ROOT)}")
            row = base_row(cfg, v, meta, ctx, kv, status, cmd, peak, "; ".join(notes))
            if tps is not None:
                row.update({
                    "decode_tok_s_median": tps,
                    "decode_tok_s_p95": tps + 1.645 * sd if sd is not None else None,
                    "cv": sd / tps if tps else None,
                })
            row["fa_active"] = active
            common.append_jsonl(out, row)
            if status == "ok":
                print(f"{v['name']:8s} kv={kv:6s} ctx={ctx:5d} decode={tps:7.2f} tok/s "
                      f"cv={(sd / tps if tps else 0):.1%} peak={peak:.0f}MB FA={active}")
            else:
                print(f"{v['name']:8s} kv={kv:6s} ctx={ctx:5d} -> {status} "
                      f"(decode={tps}, FA={active})")


def quality_grid(cfg: dict, v: dict, meta: dict, ctx: int, kv_types: list[str],
                 chunks: int, threads: int, out: str, skip_existing: bool = False) -> None:
    perplexity = common.bin_path(cfg, "perplexity")
    for kv in kv_types:
        if skip_existing and cell_completed(v["name"], kv, ctx, "ppl", out):
            print(f"{v['name']:8s} kv={kv:6s} ctx={ctx:5d} ppl skipped (already completed)")
            continue
        log = common.LOGS / "kv" / f"{v['name']}_{kv}_{ctx}_ppl_c{chunks}.log"
        cmd = [perplexity, "-m", common.resolve(v["path"]),
               "-f", ROOT / "data" / "wikitext-2-raw" / "wiki.test.raw",
               "-c", str(ctx), "-b", str(max(256, min(2048, ctx))), "-ub", "512", "-t", str(threads),
               "--chunks", str(chunks), "--no-warmup", "-fa", "on", "-v",
               "-ctk", kv, "-ctv", kv]
        rc, peak = common.run_with_peak_rss(cmd, log, timeout=1800)
        text = log.read_text(encoding="utf-8", errors="replace")
        ppl = common.parse_ppl(text)
        active = fa_state(text)
        status = "ok" if rc == 0 and ppl is not None else common.classify_failure(text)
        notes = [f"KV quality at ctx={ctx}", f"chunks={chunks}", "explicit -fa on",
                 f"flash_attention_active={active}"]
        if kv != "f16" and active is not True and status == "ok":
            status = "failed"
            notes.append("quantized V without verified flash attention")
        if status == "ok" and ppl is not None and ppl > 100.0 and kv != "f16":
            status = "failed"
            notes.append("implausible KV PPL (>100): quantized V numerically broken on this CPU backend")
        if status != "ok":
            notes.append(f"rc={rc}; see {log.relative_to(ROOT)}")
        row = base_row(cfg, v, meta, ctx, kv, status, cmd, peak, "; ".join(notes))
        row["ppl"] = ppl
        row["fa_active"] = active
        common.append_jsonl(out, row)
        print(f"{v['name']:8s} kv={kv:6s} ctx={ctx:5d} ppl={ppl} status={status} FA={active}")


def main() -> int:
    cfg = common.load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True)
    p.add_argument("--contexts", default=",".join(map(str, cfg["bench"]["kv_contexts"])))
    p.add_argument("--kv-types", default=",".join(cfg["bench"]["kv_types"]))
    p.add_argument("--reps", type=int, default=int(cfg["bench"]["kv_reps"]))
    p.add_argument("--threads", type=int, default=common.chosen_threads(cfg))
    p.add_argument("--quality", action="store_true")
    p.add_argument("--skip-existing", action="store_true",
                   help="skip cells already completed under explicit -fa on")
    p.add_argument("--chunks", type=int, default=int(cfg["bench"]["kv_ppl_chunks"]))
    p.add_argument("--out", default="results/raw/kv.jsonl")
    args = p.parse_args()

    v = common.variant(cfg, args.variant)
    model = common.resolve(v["path"])
    if not common.valid_gguf(model):
        print(f"ERROR: missing or invalid model {model}", file=sys.stderr)
        return 2
    meta = common.gguf_meta(model)
    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    kv_types = [x.strip() for x in args.kv_types.split(",") if x.strip()]

    if args.quality:
        for ctx in contexts:
            quality_grid(cfg, v, meta, ctx, kv_types, args.chunks, args.threads, args.out,
                         skip_existing=args.skip_existing)
    else:
        decode_grid(cfg, v, meta, contexts, kv_types, args.reps, args.threads, args.out,
                    skip_existing=args.skip_existing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
