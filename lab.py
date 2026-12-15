"""QuantLab lab command-line interface.

The benchmark pipeline in ``make.py`` reproduces the published study. This
module is the day-to-day lab surface: inspect GGUF/HF models, convert a
Hugging Face checkpoint to GGUF, quantize any GGUF, run a quick generation,
or run an ad-hoc llama.cpp benchmark without editing the study config.

Examples (from the repository root, using the project venv)::

    .\\.venv\\Scripts\\python lab.py doctor
    .\\.venv\\Scripts\\python lab.py models
    .\\.venv\\Scripts\\python lab.py inspect models\\gguf\\qwen2.5-1.5b-instruct-q4_k_m.gguf
    .\\.venv\\Scripts\\python lab.py quantize --input models\\gguf\\...-f16.gguf \
        --output models\\gguf\\my-q4_k_m.gguf --type Q4_K_M
    .\\.venv\\Scripts\\python lab.py generate --model models\\gguf\\my-q4_k_m.gguf \
        --prompt "The capital of France is" --tokens 32
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import common  # noqa: E402

QUANT_TYPES = (
    "COPY", "F32", "F16", "BF16", "Q8_0", "Q6_K",
    "Q5_K_M", "Q5_K_S", "Q5_K", "Q5_1", "Q5_0",
    "Q4_K_M", "Q4_K_S", "Q4_K", "Q4_1", "Q4_0",
    "Q3_K_M", "Q3_K_L", "Q3_K_S", "Q3_K",
    "Q2_K", "Q2_K_S",
    "IQ4_NL", "IQ4_XS", "IQ3_XS", "IQ3_XXS", "IQ3_S", "IQ3_M",
    "IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_S", "IQ1_M",
    "TQ1_0", "TQ2_0", "MXFP4_MOE", "Q1_0", "Q2_0",
)

LAB_LOGS = common.LOGS / "lab"


def validate_quant_type(value: str) -> str:
    normalized = str(value).strip().upper()
    if normalized not in QUANT_TYPES:
        raise argparse.ArgumentTypeError(
            f"unsupported quantization type {value!r}; choices: {', '.join(QUANT_TYPES)}")
    return normalized


def _rel(path: str | Path) -> str:
    p = Path(path)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def inspect_model(path: str | Path, cfg: dict | None = None) -> dict:
    """Return validated GGUF metadata plus derived size fields."""
    p = common.resolve(path)
    if not p.exists():
        raise FileNotFoundError(f"model not found: {p}")
    if not common.valid_gguf(p):
        raise ValueError(f"invalid or unreadable GGUF: {p}")
    meta = common.gguf_meta(p)
    meta.update({
        "path": _rel(p),
        "size_mb": meta["file_bytes"] / 2**20,
        "bits_per_weight": meta["file_bytes"] * 8 / meta["n_params"] if meta["n_params"] else None,
        "sha256": common.sha256_file(p),
    })
    return meta


def list_models(cfg: dict) -> list[dict]:
    rows: list[dict] = []
    seen: set[Path] = set()
    for v in cfg.get("variants", []):
        p = common.resolve(v["path"])
        seen.add(p.resolve() if p.exists() else p)
        row = {
            "name": v["name"], "quant": v.get("quant"), "path": _rel(p),
            "configured": True, "exists": p.exists(), "valid": False,
            "size_mb": None, "bits_per_weight": None, "n_params": None,
        }
        if p.exists() and common.valid_gguf(p):
            meta = common.gguf_meta(p)
            row.update({
                "valid": True,
                "size_mb": meta["file_bytes"] / 2**20,
                "bits_per_weight": meta["file_bytes"] * 8 / meta["n_params"] if meta["n_params"] else None,
                "n_params": meta["n_params"],
                "arch": meta["arch"],
            })
        rows.append(row)
    model_dir = common.resolve("models/gguf")
    if model_dir.exists():
        for p in sorted(model_dir.glob("*.gguf")):
            if p.resolve() in seen:
                continue
            row = {
                "name": p.stem, "quant": None, "path": _rel(p),
                "configured": False, "exists": True, "valid": False,
                "size_mb": p.stat().st_size / 2**20,
                "bits_per_weight": None, "n_params": None,
            }
            if common.valid_gguf(p):
                meta = common.gguf_meta(p)
                row.update({
                    "valid": True,
                    "bits_per_weight": meta["file_bytes"] * 8 / meta["n_params"] if meta["n_params"] else None,
                    "n_params": meta["n_params"],
                    "arch": meta["arch"],
                })
            rows.append(row)
    return rows


def collect_doctor(cfg: dict) -> dict:
    import psutil

    binaries = {k: common.bin_path(cfg, k).exists() for k in ("bench", "cli", "perplexity", "quantize")}
    source_dir = common.resolve(cfg["llama_cpp"]["source_dir"])
    converter = source_dir / "convert_hf_to_gguf.py"
    data = {
        "wikitext2": (ROOT / "data" / "wikitext-2-raw" / "wiki.test.raw").exists(),
        "hellaswag": (ROOT / "data" / "hellaswag_val_full.txt").exists(),
        "winogrande": (ROOT / "data" / "winogrande-debiased-eval.csv").exists(),
    }
    models = list_models(cfg)
    valid_models = sum(1 for m in models if m.get("valid"))
    mem = psutil.virtual_memory()
    warnings = []
    if not all(data.values()):
        warnings.append("one or more optional evaluation datasets are missing")
    if valid_models == 0:
        warnings.append("no valid GGUF models found; run download/variants first")
    return {
        "llama_cpp_release": cfg["llama_cpp"]["release"],
        "binaries": binaries,
        "converter": converter.exists(),
        "data": data,
        "models_total": len(models),
        "models_valid": valid_models,
        "chosen_threads": common.chosen_threads(cfg),
        "ram_total_gb": mem.total / 2**30,
        "ram_available_gb": mem.available / 2**30,
        "free_disk_gb": round(common.free_disk_gb(), 2),
        "versions": common.library_versions(),
        "required_ok": all(binaries.values()) and converter.exists(),
        "warnings": warnings,
    }


def print_doctor(report: dict) -> None:
    print(f"llama.cpp: {report['llama_cpp_release']}  chosen threads: {report['chosen_threads']}")
    print("\nBinaries:")
    for name, ok in report["binaries"].items():
        print(f"  {name:12s} {'ok' if ok else 'MISSING'}")
    print(f"  {'converter':12s} {'ok' if report['converter'] else 'MISSING'}")
    print("\nData:")
    for name, ok in report["data"].items():
        print(f"  {name:12s} {'ok' if ok else 'missing'}")
    print(f"\nModels: {report['models_valid']} valid / {report['models_total']} found")
    print(f"RAM: {report['ram_available_gb']:.2f} GB available of {report['ram_total_gb']:.2f} GB; "
          f"disk free: {report['free_disk_gb']} GB")
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")
    print(f"required: {'ok' if report['required_ok'] else 'FAILED'}")


def _append_row(filename: str, row: dict) -> None:
    common.append_jsonl(common.RAW / filename, row)


def quantize_model(cfg: dict, input_path: str | Path, output_path: str | Path, qtype: str,
                   threads: int, *, allow_requantize: bool = False, overwrite: bool = False,
                   dry_run: bool = False, timeout: int | None = 3600) -> dict:
    """Quantize one GGUF with llama-quantize and append a lab run row."""
    qtype = validate_quant_type(qtype)
    inp = common.resolve(input_path)
    if not inp.exists() or not common.valid_gguf(inp):
        raise FileNotFoundError(f"input GGUF missing or invalid: {inp}")
    quantize = common.bin_path(cfg, "quantize")
    stamp = int(time.time() * 1000)

    if dry_run:
        cmd = [quantize, "--dry-run", "--max-buffer-size", "128", inp, qtype]
        log = LAB_LOGS / f"quantize-dryrun-{stamp}.log"
        rc = common.run_logged(cmd, log, timeout=timeout)
        return {
            "run_id": f"lab-quantize-dryrun-{stamp}", "timestamp": common.now_iso(),
            "input": _rel(inp), "output": None, "type": qtype, "threads": threads,
            "status": "ok" if rc == 0 else common.classify_failure(common.tail(log, 100)),
            "rc": rc, "cmd": " ".join(map(str, cmd)), "log": _rel(log),
            "notes": "dry run; no file written",
        }

    out = common.resolve(output_path)
    if out.exists() and not overwrite:
        raise FileExistsError(f"output exists (pass --overwrite to replace): {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    cmd = [quantize, "--max-buffer-size", "128"]
    if allow_requantize:
        cmd.append("--allow-requantize")
    cmd += [inp, tmp, qtype, str(threads)]
    log = LAB_LOGS / f"quantize-{out.stem}-{stamp}.log"
    t0 = time.time()
    rc, peak = common.run_with_peak_rss(cmd, log, timeout=timeout)
    elapsed = time.time() - t0
    valid = tmp.exists() and common.valid_gguf(tmp)
    status = "ok" if rc == 0 and valid else "failed"
    notes = ""
    if valid:
        tmp.replace(out)
        if rc != 0:
            notes = f"valid GGUF written but llama-quantize exited {rc}"
    elif tmp.exists():
        tmp.unlink()
        notes = "quantizer produced no valid GGUF"
    row = {
        "run_id": f"lab-quantize-{stamp}", "timestamp": common.now_iso(),
        "input": _rel(inp), "output": _rel(out), "type": qtype, "threads": threads,
        "status": status, "rc": rc, "elapsed_s": elapsed, "mem_process_peak_mb": peak,
        "cmd": " ".join(map(str, cmd)), "log": _rel(log), "notes": notes,
    }
    if status == "ok":
        meta = inspect_model(out, cfg)
        row.update({"file_bytes": meta["file_bytes"], "n_params": meta["n_params"],
                    "bits_per_weight": meta["bits_per_weight"]})
    _append_row("lab_quantizations.jsonl", row)
    return row


def convert_hf(cfg: dict, hf_dir: str | Path, output_path: str | Path, outtype: str = "f16",
               *, overwrite: bool = False, timeout: int | None = 3600) -> dict:
    """Convert a local Hugging Face checkpoint directory to a GGUF file."""
    outtype = str(outtype).strip().lower()
    if outtype not in ("f16", "f32", "bf16", "q8_0"):
        raise ValueError(f"unsupported conversion outtype {outtype!r}")
    src = common.resolve(hf_dir)
    weights = [p for p in src.glob("*.safetensors") if common.safetensors_ok(p)] if src.exists() else []
    if not weights:
        raise FileNotFoundError(f"no valid safetensors found under {src}")
    out = common.resolve(output_path)
    if out.exists() and not overwrite:
        raise FileExistsError(f"output exists (pass --overwrite to replace): {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    source_dir = common.resolve(cfg["llama_cpp"]["source_dir"])
    converter = source_dir / "convert_hf_to_gguf.py"
    if not converter.exists():
        raise FileNotFoundError(f"converter not found: {converter}")
    stamp = int(time.time() * 1000)
    cmd = [sys.executable, converter, src, "--outfile", tmp,
           "--outtype", outtype, "--use-temp-file"]
    env = {"PYTHONPATH": str(source_dir / "gguf-py")}
    log = LAB_LOGS / f"convert-{out.stem}-{stamp}.log"
    t0 = time.time()
    rc = common.run_logged(cmd, log, timeout=timeout, env=env)
    elapsed = time.time() - t0
    valid = tmp.exists() and common.valid_gguf(tmp)
    status = "ok" if valid else "failed"
    if valid:
        tmp.replace(out)
    elif tmp.exists():
        tmp.unlink()
    row = {
        "run_id": f"lab-convert-{stamp}", "timestamp": common.now_iso(),
        "hf_dir": _rel(src), "output": _rel(out), "outtype": outtype,
        "status": status, "rc": rc, "elapsed_s": elapsed,
        "cmd": " ".join(map(str, cmd)), "log": _rel(log),
        "notes": "" if status == "ok" else "converter produced no valid GGUF",
    }
    if status == "ok":
        meta = inspect_model(out, cfg)
        row.update({"file_bytes": meta["file_bytes"], "n_params": meta["n_params"],
                    "bits_per_weight": meta["bits_per_weight"]})
    _append_row("lab_conversions.jsonl", row)
    return row


def generate_text(cfg: dict, model_path: str | Path, prompt: str, *, tokens: int = 64,
                  threads: int | None = None, temperature: float = 0.0, seed: int = 1234,
                  context: int = 2048, timeout: int | None = 900) -> dict:
    model = common.resolve(model_path)
    if not model.exists() or not common.valid_gguf(model):
        raise FileNotFoundError(f"model GGUF missing or invalid: {model}")
    threads = threads or common.chosen_threads(cfg)
    stamp = int(time.time() * 1000)
    log = LAB_LOGS / f"generate-{model.stem}-{stamp}.log"
    cmd = [common.bin_path(cfg, "cli"), "-m", model, "-p", prompt, "-n", str(tokens),
           "-c", str(context), "-t", str(threads), "-s", str(seed),
           "--temp", str(temperature), "--no-warmup", "--no-display-prompt", "-fa", "auto"]
    if temperature == 0:
        cmd += ["--top-k", "1"]
    t0 = time.time()
    rc, peak = common.run_with_peak_rss(cmd, log, timeout=timeout)
    elapsed = time.time() - t0
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    row = {
        "run_id": f"lab-generate-{stamp}", "timestamp": common.now_iso(),
        "model": _rel(model), "prompt": prompt, "tokens": tokens, "threads": threads,
        "temperature": temperature, "seed": seed, "context": context,
        "status": "ok" if rc == 0 else common.classify_failure(text),
        "rc": rc, "elapsed_s": elapsed, "mem_process_peak_mb": peak,
        "cmd": " ".join(map(str, cmd)), "log": _rel(log),
        "output_tail": "\n".join(text.splitlines()[-25:]),
    }
    _append_row("lab_generations.jsonl", row)
    return row


def _median(values: list[float]) -> float | None:
    vals = sorted(float(v) for v in values if float(v) > 0)
    return statistics.median(vals) if vals else None


def bench_model(cfg: dict, model_path: str | Path, prompt_lens: list[int], *,
                decode_tokens: int = 64, reps: int = 1, threads: int | None = None,
                timeout: int | None = 3600) -> list[dict]:
    model = common.resolve(model_path)
    if not model.exists() or not common.valid_gguf(model):
        raise FileNotFoundError(f"model GGUF missing or invalid: {model}")
    threads = threads or common.chosen_threads(cfg)
    meta = inspect_model(model, cfg)
    bench = common.bin_path(cfg, "bench")
    stamp = int(time.time() * 1000)
    batch = str(cfg["bench"]["batch_size"])
    ubatch = str(cfg["bench"]["ubatch_size"])
    lens = ",".join(map(str, prompt_lens))
    cmd_pp = [bench, "-m", model, "-p", lens, "-n", "0", "-r", str(reps), "-t", str(threads),
              "-b", batch, "-ub", ubatch, "-fa", "auto", "-o", "jsonl"]
    cmd_tg = [bench, "-m", model, "-p", "0", "-n", str(decode_tokens), "-d", lens,
              "-r", str(reps), "-t", str(threads), "-b", batch, "-ub", ubatch,
              "-fa", "auto", "-o", "jsonl"]
    log_pp = LAB_LOGS / f"bench-{model.stem}-{stamp}-pp.log"
    log_tg = LAB_LOGS / f"bench-{model.stem}-{stamp}-tg.log"
    rc_pp, peak_pp = common.run_with_peak_rss(cmd_pp, log_pp, timeout=timeout)
    rc_tg, peak_tg = common.run_with_peak_rss(cmd_tg, log_tg, timeout=timeout)
    rows_pp = common.extract_jsonl(log_pp.read_text(encoding="utf-8", errors="replace")) if log_pp.exists() else []
    rows_tg = common.extract_jsonl(log_tg.read_text(encoding="utf-8", errors="replace")) if log_tg.exists() else []
    peak = max(peak_pp, peak_tg)
    out_rows: list[dict] = []
    for length in prompt_lens:
        pp = next((r for r in rows_pp if int(r.get("n_prompt", 0)) == length and int(r.get("n_gen", 0)) == 0), None)
        tg = next((r for r in rows_tg if int(r.get("n_gen", 0)) == decode_tokens and int(r.get("n_depth", 0)) == length), None)
        pp_ts = _median([float(x) for x in (pp or {}).get("samples_ts") or []]) or (float(pp["avg_ts"]) if pp and pp.get("avg_ts") else None)
        tg_ts = _median([float(x) for x in (tg or {}).get("samples_ts") or []]) or (float(tg["avg_ts"]) if tg and tg.get("avg_ts") else None)
        sd = float(tg.get("stddev_ts") or 0.0) if tg else None
        row = {
            "run_id": f"lab-bench-{stamp}-{length}", "timestamp": common.now_iso(),
            "model": _rel(model), "n_params": meta["n_params"], "file_bytes": meta["file_bytes"],
            "bits_per_weight": meta["bits_per_weight"], "prompt_len": length,
            "decode_tokens": decode_tokens, "reps": reps, "threads": threads,
            "ttft_ms": 1000.0 * length / pp_ts if pp_ts else None,
            "decode_tok_s": tg_ts,
            "cv": sd / tg_ts if tg_ts and sd is not None else None,
            "mem_process_peak_mb": peak,
            "status": "ok" if tg and rc_tg == 0 else "failed",
            "cmd": " ; ".join(" ".join(map(str, c)) for c in (cmd_pp, cmd_tg)),
            "log_pp": _rel(log_pp), "log_tg": _rel(log_tg),
            "notes": "; ".join(x for x in (f"pp rc={rc_pp}" if rc_pp else "", f"tg rc={rc_tg}" if rc_tg else "") if x),
        }
        _append_row("lab_bench.jsonl", row)
        out_rows.append(row)
    return out_rows


def build_parser(cfg: dict) -> argparse.ArgumentParser:
    default_threads = common.chosen_threads(cfg)
    p = argparse.ArgumentParser(prog="quantlab", description="QuantLab: GGUF quantization lab and benchmark pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("doctor", help="check binaries, data, models, and host resources")
    d.add_argument("--json", action="store_true")

    m = sub.add_parser("models", help="list configured and discovered GGUF models")
    m.add_argument("--json", action="store_true")

    i = sub.add_parser("inspect", help="inspect one GGUF model")
    i.add_argument("model")
    i.add_argument("--json", action="store_true")

    q = sub.add_parser("quantize", help="quantize a GGUF with llama-quantize")
    q.add_argument("--input", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--type", required=True, type=validate_quant_type)
    q.add_argument("--threads", type=int, default=default_threads)
    q.add_argument("--allow-requantize", action="store_true")
    q.add_argument("--overwrite", action="store_true")
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--timeout", type=int, default=3600)

    c = sub.add_parser("convert", help="convert a local HF checkpoint directory to GGUF")
    c.add_argument("--hf-dir", required=True)
    c.add_argument("--output", required=True)
    c.add_argument("--outtype", default="f16", choices=["f16", "f32", "bf16", "q8_0"])
    c.add_argument("--overwrite", action="store_true")
    c.add_argument("--timeout", type=int, default=3600)

    g = sub.add_parser("generate", help="run a short llama-cli generation")
    g.add_argument("--model", required=True)
    g.add_argument("--prompt", default="The capital of France is")
    g.add_argument("--tokens", type=int, default=64)
    g.add_argument("--threads", type=int, default=default_threads)
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--seed", type=int, default=1234)
    g.add_argument("--context", type=int, default=2048)
    g.add_argument("--timeout", type=int, default=900)

    b = sub.add_parser("bench", help="ad-hoc llama-bench run for any GGUF")
    b.add_argument("--model", required=True)
    b.add_argument("--prompt-lens", default="128,512")
    b.add_argument("--decode-tokens", type=int, default=64)
    b.add_argument("--reps", type=int, default=1)
    b.add_argument("--threads", type=int, default=default_threads)
    b.add_argument("--timeout", type=int, default=3600)

    sub.add_parser("report", help="regenerate tables, plots, and FINDINGS.md from raw JSONL")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    cfg = common.load_config()
    args = build_parser(cfg).parse_args(argv)
    try:
        if args.command == "doctor":
            report = collect_doctor(cfg)
            print(json.dumps(report, indent=2) if args.json else "")
            if not args.json:
                print_doctor(report)
            return 0 if report["required_ok"] else 1
        if args.command == "models":
            rows = list_models(cfg)
            if args.json:
                print(json.dumps(rows, indent=2))
            else:
                print(f"{'name':24s} {'valid':>5s} {'size MB':>10s} {'bpw':>6s} {'params':>14s}  path")
                for r in rows:
                    print(f"{r['name']:24s} {str(r['valid']):>5s} {(r['size_mb'] or 0):10.1f} "
                          f"{(r['bits_per_weight'] or 0):6.2f} {(r['n_params'] or 0):14d}  {r['path']}")
            return 0
        if args.command == "inspect":
            meta = inspect_model(args.model, cfg)
            if args.json:
                print(json.dumps(meta, indent=2))
            else:
                for key in ("path", "arch", "n_params", "n_vocab", "n_layer", "n_head_kv",
                            "file_bytes", "size_mb", "bits_per_weight", "kv_bytes_per_token_f16", "sha256"):
                    print(f"{key:24s} {meta.get(key)}")
            return 0
        if args.command == "quantize":
            row = quantize_model(cfg, args.input, args.output, args.type, args.threads,
                                 allow_requantize=args.allow_requantize, overwrite=args.overwrite,
                                 dry_run=args.dry_run, timeout=args.timeout)
            if args.dry_run:
                print(common.tail(row["log"], 30))
            else:
                print(f"quantize: {row['status']} -> {row['output']} ({row['type']}, "
                      f"{row['elapsed_s']:.1f} s, peak {row['mem_process_peak_mb']:.0f} MB)")
                print(f"log: {row['log']}")
            return 0 if row["status"] == "ok" else 1
        if args.command == "convert":
            row = convert_hf(cfg, args.hf_dir, args.output, args.outtype,
                             overwrite=args.overwrite, timeout=args.timeout)
            print(f"convert: {row['status']} -> {row['output']} ({row['outtype']}, {row['elapsed_s']:.1f} s)")
            print(f"log: {row['log']}")
            return 0 if row["status"] == "ok" else 1
        if args.command == "generate":
            row = generate_text(cfg, args.model, args.prompt, tokens=args.tokens,
                                threads=args.threads, temperature=args.temperature,
                                seed=args.seed, context=args.context, timeout=args.timeout)
            print(row["output_tail"])
            print(f"\ngenerate: {row['status']} ({row['elapsed_s']:.2f} s, peak {row['mem_process_peak_mb']:.0f} MB); log: {row['log']}")
            return 0 if row["status"] == "ok" else 1
        if args.command == "bench":
            prompt_lens = [int(x) for x in args.prompt_lens.split(",") if x.strip()]
            rows = bench_model(cfg, args.model, prompt_lens, decode_tokens=args.decode_tokens,
                               reps=args.reps, threads=args.threads, timeout=args.timeout)
            print(f"{'prompt':>7s} {'TTFT ms':>10s} {'decode tok/s':>13s} {'CV':>7s} {'status':>7s}")
            for r in rows:
                print(f"{r['prompt_len']:7d} {(r['ttft_ms'] or 0):10.1f} {(r['decode_tok_s'] or 0):13.2f} "
                      f"{((r['cv'] or 0) * 100):6.1f}% {r['status']:>7s}")
            return 0 if all(r["status"] == "ok" for r in rows) else 1
        if args.command == "report":
            log = LAB_LOGS / "report.log"
            rc = common.run_logged([sys.executable, ROOT / "analysis" / "make_report.py"], log, timeout=900)
            print(common.tail(log, 10))
            return rc
    except (FileExistsError, FileNotFoundError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
