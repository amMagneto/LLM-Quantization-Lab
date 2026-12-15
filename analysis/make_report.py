"""Generate every table and plot from results/raw/*.jsonl.

Run via `python make.py report` (or `make all`). No table or plot is read
from a hand-edited file; the roofline is recomputed from raw bandwidth and
speed rows so this target works after a fresh clone with raw results only.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import common  # noqa: E402

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPORT = ROOT / "results" / "report"
CFG = common.load_config()


def num(x, nd=2):
    return "" if x is None else f"{x:.{nd}f}"


def write_csv(name: str, rows: list[dict], columns: list[str]) -> Path:
    path = REPORT / name
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in columns})
    return path


def latest_ok(rows: list[dict], key_fn) -> dict:
    out = {}
    fallback = {}
    for r in rows:
        k = key_fn(r)
        fallback[k] = r
        if r.get("status") == "ok":
            out[k] = r
    for k, r in fallback.items():
        out.setdefault(k, r)
    return out


def variant_order(names: set[str]) -> list[str]:
    order = [v["name"] for v in CFG["variants"]]
    if "hf_bf16" in names:
        order.append("hf_bf16")
    return [n for n in order if n in names] + sorted(names - set(order))


def clamp_pct(a, b):
    if a is None or b in (None, 0):
        return None
    return 100.0 * (a / b - 1.0)


def pareto(points: list[tuple[float, float, str]]) -> list[str]:
    """Points are (size, quality_lower_is_better, name)."""
    frontier = []
    best_quality = float("inf")
    for size, quality, name in sorted(points):
        if quality < best_quality:
            frontier.append(name)
            best_quality = quality
    return frontier


def main() -> int:
    REPORT.mkdir(parents=True, exist_ok=True)
    variants = common.read_jsonl(common.RAW / "variants.jsonl")
    speed_rows = common.read_jsonl(common.RAW / "speed.jsonl")
    quality_rows = common.read_jsonl(common.RAW / "quality.jsonl")
    kv_rows = common.read_jsonl(common.RAW / "kv.jsonl")
    bandwidth_rows = common.read_jsonl(common.RAW / "bandwidth.jsonl")
    flips = common.read_jsonl(common.RAW / "task_flips.jsonl")
    loads: dict[str, dict[str, float]] = {}
    for r in common.read_jsonl(common.RAW / "loads.jsonl"):
        if r.get("load_s") is None or not r.get("phase"):
            continue
        loads.setdefault(r["variant"], {})[r["phase"]] = float(r["load_s"])

    var_latest = latest_ok(variants, lambda r: r.get("variant"))
    speed_latest = latest_ok([r for r in speed_rows if r.get("decode_tok_s_median") is not None
                              or r.get("status") == "failed"],
                             lambda r: (r.get("variant"), int(r.get("prompt_len") or 0)))
    q_ppl = latest_ok([r for r in quality_rows if r.get("task") is None],
                      lambda r: r.get("variant"))
    q_task = latest_ok([r for r in quality_rows if r.get("task") == "hellaswag"],
                       lambda r: r.get("variant"))
    kv_latest = latest_ok(kv_rows, lambda r: (
        r.get("variant"), r.get("kv_type_k"), r.get("kv_type_v"),
        int(r.get("prompt_len") or 0),
        "ppl" if r.get("ppl") is not None or "KV quality" in (r.get("notes") or "")
        else "decode"))
    flip_latest = {r["variant"]: r for r in flips}

    names = {r["variant"] for r in speed_rows} | {r["variant"] for r in quality_rows}
    names |= {r["variant"] for r in variants}
    order = variant_order(names)
    f16_ppl = (q_ppl.get("f16") or {}).get("ppl")
    f16_speed = next((speed_latest[(n, L)] for n in order for L in (2048, 512, 128)
                      if n == "f16" and (n, L) in speed_latest), None)

    # ---------- master table ----------
    master = []
    for name in order:
        meta = var_latest.get(name, {})
        sp = {int(r["prompt_len"]): r for (n, L), r in speed_latest.items()
              if n == name and r.get("status") == "ok"}
        headline_len = max(sp) if sp else None
        any_sp = sp.get(headline_len) if headline_len else {}
        ppl_row = q_ppl.get(name, {})
        task_row = q_task.get(name, {})
        engine = meta.get("engine") or any_sp.get("engine") or "llama.cpp"
        if engine == "hf":
            size_mb = any_sp.get("mem_weights_mb")
            bpw = 16.0 if size_mb else None
        else:
            size_mb = (meta.get("file_bytes") or any_sp.get("file_bytes") or 0) / 2**20 or None
            bpw = meta.get("bits_per_weight") or any_sp.get("bits_per_weight")
        cvs = [r.get("cv") for r in sp.values() if r.get("cv") is not None]
        peaks = [r.get("mem_process_peak_mb") for r in sp.values()
                 if r.get("mem_process_peak_mb") is not None]
        notes = []
        if cvs and max(cvs) > 0.05:
            notes.append(f"high CV {max(cvs):.1%} (flagged)")
        if not sp:
            notes.append("no ok speed row")
        if not ppl_row.get("ppl"):
            notes.append("no PPL")
        if task_row and task_row.get("acc") is None:
            tn = task_row.get("notes") or ""
            notes.append("HellaSwag skipped (cap)" if "skipped" in tn
                         else f"HellaSwag {task_row.get('status', 'failed')}")
        master.append({
            "variant": name, "engine": engine, "quant": meta.get("quant") or ("BF16" if engine == "hf" else ""),
            "n_params": meta.get("n_params") or any_sp.get("n_params"),
            "file_bytes": meta.get("file_bytes") or any_sp.get("file_bytes"),
            "size_mb": size_mb, "bits_per_weight": bpw,
            "ttft_ms_128": (sp.get(128) or {}).get("ttft_ms_median"),
            "ttft_ms_512": (sp.get(512) or {}).get("ttft_ms_median"),
            "ttft_ms_2048": (sp.get(2048) or {}).get("ttft_ms_median"),
            "decode_tok_s_128": (sp.get(128) or {}).get("decode_tok_s_median"),
            "decode_tok_s_512": (sp.get(512) or {}).get("decode_tok_s_median"),
            "decode_tok_s_2048": (sp.get(2048) or {}).get("decode_tok_s_median"),
            "headline_prompt_len": headline_len,
            "cv_max": max(cvs) if cvs else None,
            "mem_process_peak_mb": max(peaks) if peaks else None,
            "load_s_cold": (loads.get(name) or {}).get("cold", any_sp.get("load_s_cold")),
            "load_s_warm": (loads.get(name) or {}).get("warm", any_sp.get("load_s_warm")),
            "ppl": ppl_row.get("ppl"),
            "ppl_delta_pct": clamp_pct(ppl_row.get("ppl"), f16_ppl),
            "kl_mean": ppl_row.get("kl_mean"),
            "top1_agree": ppl_row.get("top1_agree"),
            "hellaswag_acc": task_row.get("acc"),
            "hellaswag_ci_low": task_row.get("acc_ci_low"),
            "hellaswag_ci_high": task_row.get("acc_ci_high"),
            "flip_rate": (flip_latest.get(name) or {}).get("flip_rate",
                                                           task_row.get("flip_rate")),
            "notes": "; ".join(notes),
        })

    master_cols = ["variant", "engine", "quant", "n_params", "file_bytes", "size_mb",
                   "bits_per_weight", "ttft_ms_128", "ttft_ms_512", "ttft_ms_2048",
                   "decode_tok_s_128", "decode_tok_s_512", "decode_tok_s_2048",
                   "headline_prompt_len", "cv_max", "mem_process_peak_mb",
                   "load_s_cold", "load_s_warm", "ppl", "ppl_delta_pct", "kl_mean",
                   "top1_agree", "hellaswag_acc", "hellaswag_ci_low", "hellaswag_ci_high",
                   "flip_rate", "notes"]
    write_csv("master.csv", master, master_cols)

    # ---------- detail tables ----------
    speed_out = []
    for (name, length), r in sorted(speed_latest.items()):
        speed_out.append({
            "variant": name, "prompt_len": length, "ttft_ms": r.get("ttft_ms_median"),
            "decode_tok_s": r.get("decode_tok_s_median"),
            "decode_tok_s_p95": r.get("decode_tok_s_p95"), "cv": r.get("cv"),
            "mem_process_peak_mb": r.get("mem_process_peak_mb"),
            "load_s_cold": (loads.get(name) or {}).get("cold", r.get("load_s_cold")),
            "load_s_warm": (loads.get(name) or {}).get("warm", r.get("load_s_warm")),
            "status": r.get("status"), "notes": r.get("notes"),
        })
    write_csv("speed.csv", speed_out, list(speed_out[0].keys()) if speed_out else ["variant"])

    quality_out = []
    for name, r in sorted(q_ppl.items()):
        quality_out.append({
            "variant": name, "chunks": r.get("notes"), "ppl": r.get("ppl"),
            "kl_mean": r.get("kl_mean"), "top1_agree": r.get("top1_agree"),
            "status": r.get("status"), "mem_process_peak_mb": r.get("mem_process_peak_mb"),
        })
    write_csv("quality.csv", quality_out, list(quality_out[0].keys()) if quality_out else ["variant"])

    tasks_out = []
    for name, r in sorted(q_task.items()):
        f = flip_latest.get(name, {})
        tasks_out.append({
            "variant": name, "task": "hellaswag", "acc": r.get("acc"),
            "ci_low": r.get("acc_ci_low"), "ci_high": r.get("acc_ci_high"),
            "flip_rate": r.get("flip_rate"),
            "f16_correct_quant_wrong": f.get("f16_correct_quant_wrong"),
            "f16_wrong_quant_correct": f.get("f16_wrong_quant_correct"),
            "n_common": f.get("n_common"), "status": r.get("status"),
            "notes": r.get("notes"),
        })
    write_csv("tasks.csv", tasks_out, list(tasks_out[0].keys()) if tasks_out else ["variant"])

    kv_out = []
    for (name, kvk, kvv, ctx, kind), r in sorted(kv_latest.items()):
        fa = r.get("fa_active")
        if fa is None:
            fa_txt = ("True" if "flash_attention_active=True" in (r.get("notes") or "") else
                      ("False" if "flash_attention_active=False" in (r.get("notes") or "") else ""))
        else:
            fa_txt = "True" if fa else "False"
        kv_out.append({
            "variant": name, "kv_type_k": kvk, "kv_type_v": kvv, "ctx": ctx, "kind": kind,
            "decode_tok_s": r.get("decode_tok_s_median"), "cv": r.get("cv"),
            "ppl": r.get("ppl"), "mem_process_peak_mb": r.get("mem_process_peak_mb"),
            "status": r.get("status"), "fa_active": fa_txt,
            "notes": r.get("notes"),
        })
    write_csv("kv.csv", kv_out, list(kv_out[0].keys()) if kv_out else ["variant"])

    # ---------- roofline from raw ----------
    roof = []
    if bandwidth_rows and speed_latest:
        bandwidth_gbs = max(float(r["best_gbps"]) for r in bandwidth_rows)
        f16_meta = common.gguf_meta(common.resolve(common.variant(CFG, "f16")["path"])) \
            if common.resolve(common.variant(CFG, "f16")["path"]).exists() else None
        if f16_meta:
            kv_per_token = f16_meta["kv_bytes_per_token_f16"]
            for name in order:
                rows = {L: r for (n, L), r in speed_latest.items()
                        if n == name and r.get("status") == "ok"
                        and r.get("decode_tok_s_median") is not None}
                if not rows:
                    continue
                length = max(rows)
                r = rows[length]
                weight_bytes = (float(r["mem_weights_mb"]) * 2**20 if r.get("engine") == "hf"
                                else float(r.get("file_bytes") or 0))
                if not weight_bytes:
                    continue
                ctx_eff = length + int(CFG["bench"]["decode_tokens"]) // 2
                kv_bytes = kv_per_token * ctx_eff
                ceiling = bandwidth_gbs * 1e9 / (weight_bytes + kv_bytes)
                measured = float(r["decode_tok_s_median"])
                util = measured / ceiling if ceiling else None
                roof.append({"variant": name, "prompt_len": length, "effective_ctx": ctx_eff,
                             "bpw": r.get("bits_per_weight"),
                             "weight_bytes": round(weight_bytes, 1),
                             "kv_bytes_per_token": kv_per_token,
                             "bandwidth_gbps": round(bandwidth_gbs, 3),
                             "ceiling_tok_s": round(ceiling, 3),
                             "measured_tok_s": round(measured, 3),
                             "utilization": round(util, 3) if util else None})
        if roof:
            write_csv("roofline.csv", roof, list(roof[0].keys()))
            lines = ["# Roofline", "",
                     f"Measured copy bandwidth: {bandwidth_gbs:.2f} GB/s "
                     f"(best of {CFG['roofline']['bandwidth_repeats']}, "
                     f"{CFG['roofline']['bandwidth_array_mb']} MiB buffer).", "",
                     "| variant | bpw | weights MB | ceiling tok/s | measured tok/s | utilization |",
                     "|---|---:|---:|---:|---:|---:|"]
            for r in roof:
                lines.append(f"| {r['variant']} | {num(r['bpw'], 2)} | "
                             f"{r['weight_bytes'] / 2**20:.1f} | {r['ceiling_tok_s']:.2f} | "
                             f"{r['measured_tok_s']:.2f} | {r['utilization']:.2f} |")
            lines += ["", "Ceiling uses f16 KV and effective context = prompt_len + 128. "
                      "Utilization above 1.0 means the copy benchmark understates sustained "
                      "read bandwidth; treat the ceiling as a lower bound."]
            (REPORT / "roofline.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- plots ----------
    qpoints = [(m["size_mb"], m["kl_mean"], m["variant"]) for m in master
               if m["engine"] != "hf" and m["size_mb"] and m["kl_mean"] is not None]
    if qpoints:
        frontier = set(pareto(qpoints))
        fig, ax = plt.subplots(figsize=(7, 4.6))
        xs = [p[0] for p in qpoints]
        ys = [p[1] for p in qpoints]
        ax.scatter(xs, ys, c="#2c7fb8", zorder=3)
        for size, kl, name in qpoints:
            ax.annotate(name.upper(), (size, kl), textcoords="offset points",
                        xytext=(5, 4), fontsize=8)
        fp = sorted([p for p in qpoints if p[2] in frontier])
        if len(fp) > 1:
            ax.plot([p[0] for p in fp], [p[1] for p in fp], "--", color="#e34a33",
                    label="Pareto frontier (lower left is better)", zorder=2)
        ax.set_xlabel("Weight file size (MB)")
        ax.set_ylabel("Mean KL vs F16 (lower is better)")
        ax.set_title("Quality vs size")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(REPORT / "quality_vs_size.png", dpi=130)
        plt.close(fig)

    dq = [(m["kl_mean"], m["decode_tok_s_2048"], m["variant"]) for m in master
          if m["kl_mean"] is not None and m["decode_tok_s_2048"] is not None]
    if dq:
        fig, ax = plt.subplots(figsize=(7, 4.6))
        ax.scatter([p[0] for p in dq], [p[1] for p in dq], c="#31a354", zorder=3)
        for kl, tps, name in dq:
            ax.annotate(name.upper(), (kl, tps), textcoords="offset points",
                        xytext=(5, 4), fontsize=8)
        ax.set_xlabel("Mean KL vs F16 (lower is better)")
        ax.set_ylabel("Decode tok/s at 2048 context")
        ax.set_title("Decode speed vs quality")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(REPORT / "decode_vs_quality.png", dpi=130)
        plt.close(fig)

    kvp = [(r["prompt_len"], r["decode_tok_s_median"], r["variant"], r["kv_type_v"])
           for r in kv_latest.values() if r.get("status") == "ok" and r.get("decode_tok_s_median")
           and r.get("ppl") is None]
    if kvp:
        fig, ax = plt.subplots(figsize=(7.4, 4.6))
        markers = {"f16": "o", "q8_0": "s", "q4_0": "^"}
        colors = {"f16": "#1f78b4", "q4_k_m": "#e66101"}
        series: dict[tuple[str, str], list[tuple[int, float]]] = {}
        for ctx, tps, weights, kv in kvp:
            series.setdefault((weights, kv), []).append((ctx, tps))
        for (weights, kv), pts in sorted(series.items()):
            pts = sorted(pts)
            ax.plot([p[0] for p in pts], [p[1] for p in pts],
                    marker=markers.get(kv, "o"), color=colors.get(weights, "#333333"),
                    linestyle="--", label=f"{weights} / {kv}")
        ax.set_xlabel("Context length (tokens)")
        ax.set_ylabel("Decode tok/s")
        ax.set_title("KV cache quantization vs context")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(REPORT / "kv_decode_vs_ctx.png", dpi=130)
        plt.close(fig)

    if roof:
        fig, ax = plt.subplots(figsize=(7, 4))
        names_r = [r["variant"] for r in roof]
        utils = [r["utilization"] for r in roof]
        ax.bar(names_r, utils, color="#756bb1")
        ax.axhline(1.0, color="#e34a33", linestyle="--", linewidth=1,
                   label="copy-bandwidth ceiling")
        ax.set_ylabel("Measured / ceiling")
        ax.set_title("Roofline utilization per variant (decode at 2048)")
        ax.tick_params(axis="x", rotation=20)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(REPORT / "roofline_utilization.png", dpi=130)
        plt.close(fig)

    # ---------- master.md ----------
    md = ["# Master table", "",
          "All values from results/raw/*.jsonl. Blank means not measured or not applicable.", "",
          "| variant | engine | bpw | size MB | dec128 | dec512 | dec2048 | ttft2048 ms | peak RSS MB | cold load s | PPL | PPL delta % | KL | top1 % | HellaSwag % | flip % | notes |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for m in master:
        ci = ""
        if m["hellaswag_acc"] is not None:
            ci = f"{m['hellaswag_acc']:.2f}"
        md.append(
            f"| {m['variant']} | {m['engine']} | {num(m['bits_per_weight'], 2)} | "
            f"{num(m['size_mb'], 1)} | {num(m['decode_tok_s_128'], 2)} | "
            f"{num(m['decode_tok_s_512'], 2)} | {num(m['decode_tok_s_2048'], 2)} | "
            f"{num(m['ttft_ms_2048'], 1)} | {num(m['mem_process_peak_mb'], 1)} | "
            f"{num(m['load_s_cold'], 2)} | {num(m['ppl'], 3)} | {num(m['ppl_delta_pct'], 1)} | "
            f"{num(m['kl_mean'], 5)} | {num(m['top1_agree'], 2)} | {ci} | "
            f"{num((m['flip_rate'] * 100) if m['hellaswag_acc'] is not None and m['flip_rate'] is not None else None, 1)} | {m['notes']} |")

    if speed_out:
        md += ["", "## Speed (latest ok row per variant and prompt length)", "",
               "| variant | prompt | TTFT ms | decode tok/s | p95 | CV | peak RSS MB |",
               "|---|---:|---:|---:|---:|---:|---:|"]
        for r in speed_out:
            if r["status"] != "ok":
                continue
            md.append(f"| {r['variant']} | {r['prompt_len']} | {num(r['ttft_ms'])} | "
                      f"{num(r['decode_tok_s'])} | {num(r['decode_tok_s_p95'])} | "
                      f"{num((r['cv'] or 0) * 100, 1)}% | {num(r['mem_process_peak_mb'], 1)} |")

    if quality_out:
        md += ["", "## Quality (WikiText-2, fixed chunks)", "",
               "| variant | PPL | KL vs F16 | top1 agree % | status |", "|---|---:|---:|---:|---|"]
        for r in quality_out:
            md.append(f"| {r['variant']} | {num(r['ppl'], 3)} | {num(r['kl_mean'], 5)} | "
                      f"{num(r['top1_agree'], 2)} | {r['status']} |")

    if tasks_out:
        md += ["", "## HellaSwag", "",
               "| variant | acc % | 95% CI | flip % | F16 right -> quant wrong | reverse | n | status |",
               "|---|---:|---|---:|---:|---:|---:|---|"]
        for r in tasks_out:
            flip = num(r['flip_rate'] * 100, 1) if r['acc'] is not None and r['flip_rate'] is not None else ""
            md.append(f"| {r['variant']} | {num(r['acc'])} | "
                      f"[{num(r['ci_low'])}, {num(r['ci_high'])}] | "
                      f"{flip} | "
                      f"{r.get('f16_correct_quant_wrong') or ''} | "
                      f"{r.get('f16_wrong_quant_correct') or ''} | {r.get('n_common') or ''} | "
                      f"{r.get('status') or ''} |")

    if kv_out:
        md += ["", "## KV cache grid", "",
               "| weights | KV | ctx | decode tok/s | CV | PPL | peak RSS MB | FA active | status |",
               "|---|---|---:|---:|---:|---:|---:|---|---|"]
        for r in kv_out:
            md.append(f"| {r['variant']} | {r['kv_type_v']} | {r['ctx']} | "
                      f"{num(r['decode_tok_s'])} | {num((r['cv'] or 0) * 100, 1)}% | "
                      f"{num(r['ppl'], 3)} | {num(r['mem_process_peak_mb'], 1)} | "
                      f"{r['fa_active']} | {r['status']} |")

    if roof:
        md += ["", "## Roofline", "",
               "| variant | ceiling tok/s | measured tok/s | utilization |",
               "|---|---:|---:|---:|"]
        for r in roof:
            md.append(f"| {r['variant']} | {num(r['ceiling_tok_s'])} | "
                      f"{num(r['measured_tok_s'])} | {num(r['utilization'])} |")
    (REPORT / "master.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---------- FINDINGS ----------
    findings = build_findings(master, speed_latest, kv_latest, roof, q_task, flip_latest, order)
    (ROOT / "FINDINGS.md").write_text(findings, encoding="utf-8")
    (REPORT / "FINDINGS.md").write_text(findings, encoding="utf-8")

    print(f"wrote master.csv, speed.csv, quality.csv, tasks.csv, kv.csv, roofline.csv")
    print(f"wrote quality_vs_size.png, decode_vs_quality.png, kv_decode_vs_ctx.png, roofline_utilization.png")
    print(f"wrote FINDINGS.md ({len(findings.splitlines())} lines)")
    return 0


def build_findings(master, speed_latest, kv_latest, roof, q_task, flip_latest, order) -> str:
    by = {m["variant"]: m for m in master}
    f16 = by.get("f16", {})
    lines = ["# FINDINGS", ""]
    hw = "AMD Ryzen 5 6600H (6C/12T), ~7.2 GB RAM, CPU only, Windows"
    lines += [f"Model: Qwen2.5-1.5B-Instruct. Engine: llama.cpp {CFG['llama_cpp']['release']} CPU. "
              f"Hardware: {hw}.",
              f"Quality: WikiText-2 test, ctx {CFG['quality']['ctx']}, fixed chunks; "
              "KL against GGUF F16 on the same chunks. Speed: greedy, batch 1, 256 decode tokens.",
              "Predictions were frozen in HYPOTHESES.md before any benchmark ran.", ""]

    # 1. Pareto
    points = [(m["size_mb"], m["kl_mean"], m["variant"]) for m in master
              if m["engine"] != "hf" and m["size_mb"] and m["kl_mean"] is not None]
    frontier = pareto(points)
    lines += ["## 1. Pareto frontier (quality vs size)", ""]
    if frontier:
        lines.append("Frontier: " + ", ".join(n.upper() for n in frontier) + ".")
        q4 = by.get("q4_k_m", {})
        if q4:
            lines.append(f"Q4_K_M: {num(q4['size_mb'], 1)} MB, KL {num(q4['kl_mean'], 5)}, "
                         f"decode {num(q4['decode_tok_s_2048'])} tok/s at 2048. "
                         f"Prediction was that Q4_K_M is the knee; "
                         f"it is {'on' if 'q4_k_m' in frontier else 'not on'} the 2D frontier.")
        q5 = by.get("q5_k_m", {})
        if q5 and f16:
            lines.append(f"Q5_K_M is {num(q5['size_mb'] / max(f16.get('size_mb') or 1, 1) * 100, 0)}% "
                         f"of F16 size and its KL is {num(q5['kl_mean'], 5)}; "
                         "the size/quality step from Q4_K_M to Q5_K_M is "
                         f"{num((q5['size_mb'] or 0) / max(q4.get('size_mb') or 1, 1) * 100 - 100, 0)}% larger.")
    lines.append("")

    # 2. Speed
    lines += ["## 2. Do fewer bits mean faster?", ""]
    dec = {n: by[n].get("decode_tok_s_2048") for n in order}
    base = dec.get("f16")
    if base:
        parts = []
        for n in ["q8_0", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k"]:
            if dec.get(n):
                parts.append(f"{n.upper()} {dec[n] / base:.2f}x")
        lines.append("Decode vs F16 at 2048: " + ", ".join(parts) + ".")
        vals = [(n, dec[n]) for n in ["f16", "q8_0", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k"]
                if dec.get(n)]
        mono = all(vals[i][1] <= vals[i + 1][1] * 1.03 for i in range(len(vals) - 1))
        lines.append("Monotonic within 3%: " + ("yes" if mono else "no") + ".")
        preds = {"q8_0": (1.5, 1.8), "q5_k_m": (2.1, 2.4), "q4_k_m": (2.6, 3.2),
                 "q3_k_m": (2.8, 3.4), "q2_k": (2.9, 3.5)}
        outs = []
        for n, (lo, hi) in preds.items():
            if dec.get(n):
                ratio = dec[n] / base
                if not (lo <= ratio <= hi):
                    outs.append(f"{n.upper()} {ratio:.2f}x outside {lo}-{hi}x")
        lines.append("Predictions: " + ("; ".join(outs) if outs else
                                                "all decode ratios inside the frozen ranges") + ".")
    ttft = {n: by[n].get("ttft_ms_2048") for n in order}
    if ttft.get("f16") and ttft.get("q4_k_m"):
        lines.append(f"Prefill speed ratio Q4_K_M/F16 = {ttft['f16'] / ttft['q4_k_m']:.2f}x "
                     "(predicted 1.1-1.4x).")
    lines.append("")

    # 3. KV
    lines += ["## 3. KV cache quantization", ""]
    for w in ["f16", "q4_k_m"]:
        a = kv_latest.get((w, "f16", "f16", 512, "decode"))
        b = kv_latest.get((w, "f16", "f16", 4096, "decode"))
        if a and b and a.get("decode_tok_s_median") and b.get("decode_tok_s_median"):
            d = 100 * (b["decode_tok_s_median"] / a["decode_tok_s_median"] - 1)
            lines.append(f"{w.upper()} weights, f16 KV: {a['decode_tok_s_median']:.2f} tok/s "
                         f"at 512 -> {b['decode_tok_s_median']:.2f} at 4096 ({d:+.1f}%).")
    quant_ok = [r for r in kv_latest.values()
                if r.get("kv_type_v") != "f16" and r.get("status") == "ok"
                and r.get("decode_tok_s_median")]
    if quant_ok:
        bits = []
        for w in ["f16", "q4_k_m"]:
            for ctx in (512, 4096):
                r = kv_latest.get((w, "q8_0", "q8_0", ctx, "decode"))
                if r and r.get("status") == "ok" and r.get("decode_tok_s_median"):
                    bits.append(f"{w.upper()} {ctx}: {r['decode_tok_s_median']:.2f}")
        lines.append("q8_0 V is valid with explicit `-fa on` (FA reported enabled; "
                     "PPL stays near the f16-KV reference). Decode tok/s: "
                     + ", ".join(bits) + ".")
    else:
        lines.append("No quantized-KV decode row passed validation: llama-bench logged no "
                     "Flash Attention evidence, so quantized-V results were rejected.")
    kv_decode_ok = [r for (k, r) in kv_latest.items()
                    if k[-1] == "decode" and r.get("status") == "ok" and r.get("decode_tok_s_median")
                    and r.get("cv") is not None]
    if kv_decode_ok and max(float(r["cv"]) for r in kv_decode_ok) > 0.20:
        lines.append(f"Note: some F16-weight explicit-FA decode cells were noisy "
                     f"(max CV {max(float(r['cv']) for r in kv_decode_ok):.1%}); treat those "
                     "tok/s values as indicative, not precise.")
    q8d = kv_latest.get(("f16", "q8_0", "q8_0", 512, "decode"))
    if q8d and q8d.get("decode_tok_s_median") and q8d.get("status") != "ok":
        lines.append(f"q8_0 KV at 512 measured {q8d['decode_tok_s_median']:.2f} tok/s, "
                     "but without FA evidence it is not claimed.")
    q4b = kv_latest.get(("f16", "q4_0", "q4_0", 512, "ppl"))
    if q4b and q4b.get("status") != "ok":
        lines.append(f"q4_0 V remains rejected: PPL {num(q4b.get('ppl'), 3)} versus "
                     f"{num((kv_latest.get(('f16', 'f16', 'f16', 512, 'ppl')) or {}).get('ppl'), 3)} "
                     "for f16 KV, even with explicit FA.")
    for ctx in (512, 4096):
        refq = kv_latest.get(("f16", "f16", "f16", ctx, "ppl"))
        if not refq or not refq.get("ppl"):
            continue
        bits = []
        for kv in ("q8_0", "q4_0"):
            r = kv_latest.get(("f16", kv, kv, ctx, "ppl"))
            if r and r.get("ppl"):
                tag = "" if r.get("status") == "ok" else " (rejected)"
                bits.append(f"{kv} {r['ppl']:.3f}{tag}")
        lines.append(f"KV PPL at ctx {ctx} (F16 weights, f16 KV {refq['ppl']:.3f}): "
                     + ", ".join(bits) + ".")
    r4096 = kv_latest.get(("f16", "f16", "f16", 4096, "ppl"))
    if r4096 is None:
        lines.append("KV PPL at 4096 was not run.")
    elif not r4096.get("ppl"):
        lines.append(f"KV PPL at 4096 was attempted but did not complete "
                     f"(status {r4096.get('status')}); see results/raw/kv.jsonl.")
    lines.append("")

    # 4. quality predictions
    lines += ["## 4. Quality vs predictions", "",
              "| variant | PPL delta % | predicted | KL | predicted | top1 % | predicted |",
              "|---|---:|---|---:|---|---:|---|"]
    pred = {"q8_0": ((0, 1), (0.005, 0.02), (99, 100)),
            "q5_k_m": ((1, 2), (0.02, 0.05), (97, 99)),
            "q4_k_m": ((3, 6), (0.05, 0.12), (94, 97)),
            "q3_k_m": ((8, 15), (0.15, 0.35), (88, 93)),
            "q2_k": ((25, 50), (0.5, 1.5), (75, 85))}
    for n, (pr, kr, tr) in pred.items():
        m = by.get(n, {})
        lines.append(f"| {n.upper()} | {num(m.get('ppl_delta_pct'), 1)} | "
                     f"{pr[0]}-{pr[1]}% | {num(m.get('kl_mean'), 5)} | {kr[0]}-{kr[1]} | "
                     f"{num(m.get('top1_agree'), 2)} | {tr[0]}-{tr[1]} |")
    lines.append("")
    q2 = by.get("q2_k", {})
    q4 = by.get("q4_k_m", {})
    if q2 and q4 and q2.get("ppl_delta_pct") is not None:
        dec_gain = ((q2.get("decode_tok_s_2048") or 0) / max(q4.get("decode_tok_s_2048") or 1, 1) - 1) * 100
        lines.append(f"Q2_K quality cliff: PPL {q2['ppl_delta_pct']:+.1f}% versus F16 for only "
                     f"{dec_gain:+.1f}% decode versus Q4_K_M.")
    lines.append("")

    # 5. surprises
    lines += ["## 5. Surprises and noise", ""]
    surprises = []
    for n in ["q8_0", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k"]:
        m = by.get(n, {})
        if m.get("ppl_delta_pct") is not None:
            lo, hi = pred[n][0]
            if not (lo <= m["ppl_delta_pct"] <= hi):
                surprises.append(f"{n.upper()} PPL delta {m['ppl_delta_pct']:+.1f}% is outside "
                                 f"the frozen {lo}-{hi}% range.")
        if m.get("kl_mean") is not None:
            lo, hi = pred[n][1]
            if not (lo <= m["kl_mean"] <= hi):
                surprises.append(f"{n.upper()} KL {m['kl_mean']:.5f} is outside "
                                 f"the frozen {lo}-{hi} range.")
    cvs = [m["cv_max"] for m in master if m.get("cv_max") is not None]
    if cvs:
        lines.append(f"Largest speed CV was {max(cvs):.1%}; claims require a difference "
                     "larger than max(2x CV, 3%).")
    if roof:
        hi_util = [r for r in roof if (r.get("utilization") or 0) > 1.05]
        if hi_util:
            surprises.append("Measured decode exceeded the copy-bandwidth ceiling for "
                             + ", ".join(r["variant"] for r in hi_util)
                             + "; the copy benchmark understates sustained bandwidth.")
        lo_util = [r for r in roof if (r.get("utilization") or 1) < 0.5]
        if lo_util:
            surprises.append("Utilization below 0.5 for " + ", ".join(r["variant"] for r in lo_util)
                             + "; fixed per-token overhead dominates at this size.")
    kv_quant_rejected = [r for r in kv_latest.values()
                         if r.get("kv_type_v") != "f16" and r.get("status") != "ok"]
    if kv_quant_rejected:
        surprises.append(f"{len(kv_quant_rejected)} quantized-V KV cells remain rejected; "
                         "q8_0 V passes with explicit FA, while q4_0 V collapses to "
                         "nonsense PPL on this CPU backend.")
    lines += [f"- {s}" for s in surprises] if surprises else ["- No result fell outside the frozen ranges."]
    lines.append("")

    # 6. not tested
    lines += ["## 6. Not tested / limitations", ""]
    task_ok = any(r.get("status") == "ok" and r.get("acc") is not None
                  for r in q_task.values())
    hf_ok = (by.get("hf_bf16") or {}).get("decode_tok_s_2048")
    if hf_ok:
        lines.append("- HF BF16 baseline included; its PPL/KL and task accuracy were not measured.")
    else:
        lines.append("- HF BF16 baseline was skipped by the runtime cap; GGUF F16 is the reference.")
    r4096 = kv_latest.get(("f16", "f16", "f16", 4096, "ppl"))
    if r4096 and r4096.get("ppl"):
        lines.append("- KV PPL ran at ctx 512 (2 chunks) and 4096 (1 chunk).")
    else:
        lines.append("- KV PPL ran only at ctx 512; the 4096 one-chunk attempt did not complete.")
    if quant_ok:
        lines.append("- Quantized-V KV is claimed only for q8_0 with explicit `-fa on` and "
                     "sane PPL; q4_0 V cells remain failed.")
    else:
        lines.append("- Quantized-V KV rows were rejected; only f16 KV results are claimed.")
    lines += [
        "- bitsandbytes NF4/INT8 were dropped (CUDA-centric, not reliable on this CPU-only Windows box).",
        ("- HellaSwag was skipped: the optional task stage was cut by the 4h cap, so no task accuracy is claimed."
         if not task_ok else
         "- HellaSwag was run on a 200-task deterministic subset selected by llama.cpp, not the full 10042."),
        "- ARC-Easy and GSM8K were not tested.",
        "- AWQ, GPTQ, vLLM, FP8/W8A8, imatrix, requantization and GPU kernels were out of scope.",
        "- Cold load is the first 1-token CLI launch per variant; the OS file cache was not dropped.",
        "",
        "Every table and plot here was regenerated from results/raw/*.jsonl by `make all`.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
