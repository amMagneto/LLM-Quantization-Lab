"""HellaSwag via llama-perplexity's built-in task mode.

Per-item correctness is reconstructed from the cumulative accuracy rows that
llama.cpp prints after every task. Summaries add a bootstrap CI and a flip
rate against the F16 reference.

Standalone:
    python evals/task_eval.py --variant f16 --questions 200
    python evals/task_eval.py --summarize
"""

from __future__ import annotations

import argparse
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import common  # noqa: E402

ROW_RE = re.compile(r"^(\d+)\t([\d.]+)%\t\[([\d.]+)%, ([\d.]+)%\]\s*$", re.MULTILINE)


def bootstrap_ci(correct: list[int], reps: int = 2000, seed: int = 1234) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(correct)
    if n == 0:
        return (float("nan"), float("nan"))
    means = []
    for _ in range(reps):
        means.append(sum(correct[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int(0.025 * (reps - 1))]
    hi = means[int(0.975 * (reps - 1))]
    return (100.0 * lo, 100.0 * hi)


def run_variant(name: str, questions: int, threads: int, ctx: int) -> int:
    cfg = common.load_config()
    v = common.variant(cfg, name)
    model = common.resolve(v["path"])
    if not common.valid_gguf(model):
        print(f"ERROR: missing or invalid model {model}", file=sys.stderr)
        return 2
    meta = common.gguf_meta(model)
    data = ROOT / "data" / "hellaswag_val_full.txt"
    if not data.exists():
        print(f"ERROR: missing {data}", file=sys.stderr)
        return 2

    log = common.LOGS / "tasks" / f"{name}_hellaswag_{questions}.log"
    cmd = [common.bin_path(cfg, "perplexity"),
           "-m", model, "-f", data, "--hellaswag", "--hellaswag-tasks", str(questions),
           "-c", str(ctx), "-b", "2048", "-t", str(threads),
           "--no-warmup", "-fa", "auto"]
    t0 = time.time()
    rc, peak = common.run_with_peak_rss(cmd, log, timeout=5400)
    elapsed = time.time() - t0
    text = log.read_text(encoding="utf-8", errors="replace")

    rows = ROW_RE.findall(text)
    correct: dict[int, int] = {}
    prev_count = 0
    prev_index = 0
    for idx_s, acc_s, _lo, _hi in rows:
        idx = int(idx_s)
        acc = float(acc_s)
        count = round(acc / 100.0 * idx)
        delta = count - prev_count
        if delta not in (0, 1):
            delta = 1 if delta > 0 else 0
        correct[idx] = delta
        prev_count = count
        prev_index = idx

    status = "ok" if rc == 0 and len(correct) == questions else common.classify_failure(text)
    run_id = f"{name}-hellaswag-{int(time.time() * 1000)}"
    notes = [f"ctx={ctx}", f"requested={questions}", f"parsed={len(correct)}",
             "task order deterministic via llama.cpp mt19937 seed 1"]
    if len(correct) != questions and status == "ok":
        notes.append(f"incomplete: last task index {prev_index}")
    if status != "ok":
        notes.append(f"rc={rc}; see {log.relative_to(ROOT)}")
    common.append_jsonl(common.RAW / "task_runs.jsonl", {
        "ts": common.now_iso(), "run_id": run_id, "variant": name,
        "questions": questions, "parsed": len(correct), "status": status,
        "elapsed_s": elapsed, "mem_process_peak_mb": peak,
        "cmd": " ".join(map(str, cmd)), "notes": "; ".join(notes),
    })
    for idx in sorted(correct):
        common.append_jsonl(common.RAW / "task_items.jsonl", {
            "run_id": run_id, "ts": common.now_iso(), "variant": name,
            "task": "hellaswag", "task_index": idx, "correct": correct[idx],
            "n_params": meta["n_params"], "file_bytes": meta["file_bytes"],
        })
    acc = 100.0 * sum(correct.values()) / len(correct) if correct else None
    print(f"{name}: parsed {len(correct)}/{questions} tasks, acc={acc}, status={status} "
          f"({elapsed / 60:.1f} min)")
    return 0 if status == "ok" else 1


def latest_items() -> dict[str, list[dict]]:
    rows = common.read_jsonl(common.RAW / "task_items.jsonl")
    by_variant: dict[str, list[dict]] = {}
    for r in rows:
        by_variant.setdefault(r["variant"], []).append(r)
    latest: dict[str, list[dict]] = {}
    for variant, items in by_variant.items():
        run = max(items, key=lambda r: r["ts"])["run_id"]
        latest[variant] = sorted([r for r in items if r["run_id"] == run],
                                 key=lambda r: r["task_index"])
    return latest


def summarize() -> int:
    cfg = common.load_config()
    variants = list(cfg["quality"]["task_variants"])
    ref = variants[0]
    latest = latest_items()
    if not latest:
        print("no task items found", file=sys.stderr)
        return 2
    ref_map = {r["task_index"]: r["correct"] for r in latest.get(ref, [])}

    for name in variants:
        items = latest.get(name, [])
        v = common.variant(cfg, name)
        model = common.resolve(v["path"])
        meta = common.gguf_meta(model) if model.exists() else None
        if not items:
            row = {
                "run_id": f"{name}-hellaswag-{int(time.time() * 1000)}",
                "timestamp": common.now_iso(), "git_sha": common.git_sha(),
                "variant": name, "engine": "llama.cpp",
                "n_params": meta["n_params"] if meta else None,
                "file_bytes": meta["file_bytes"] if meta else None,
                "bits_per_weight": (meta["file_bytes"] * 8 / meta["n_params"]
                                    if meta and meta["n_params"] else None),
                "prompt_len": cfg["quality"]["ctx"], "batch": 1,
                "kv_type_k": "f16", "kv_type_v": "f16",
                "ttft_ms_median": None, "decode_tok_s_median": None,
                "decode_tok_s_p95": None, "cv": None,
                "load_s_cold": None, "load_s_warm": None,
                "mem_weights_mb": meta["file_bytes"] / 2**20 if meta else None,
                "mem_framework_peak_mb": None, "mem_process_peak_mb": None,
                "ppl": None, "kl_mean": None, "top1_agree": None,
                "task": "hellaswag", "acc": None, "acc_ci_low": None,
                "acc_ci_high": None, "flip_rate": None, "status": "failed",
                "notes": "no task items; run task_eval per variant first",
            }
            common.append_jsonl(common.RAW / "quality.jsonl", row)
            continue

        correct = [r["correct"] for r in items]
        acc = 100.0 * sum(correct) / len(correct)
        lo, hi = bootstrap_ci(correct)
        flip = None
        if name != ref:
            mine = {r["task_index"]: r["correct"] for r in items}
            common_idx = sorted(set(mine) & set(ref_map))
            flips = [mine[i] != ref_map[i] for i in common_idx]
            flip = sum(flips) / len(flips) if flips else None
            wrong = sum(1 for i in common_idx if ref_map[i] == 1 and mine[i] == 0)
            right = sum(1 for i in common_idx if ref_map[i] == 0 and mine[i] == 1)
            common.append_jsonl(common.RAW / "task_flips.jsonl", {
                "ts": common.now_iso(), "variant": name, "ref_variant": ref,
                "n_common": len(common_idx),
                "f16_correct_quant_wrong": wrong,
                "f16_wrong_quant_correct": right,
                "flip_rate": flip,
            })
        row = {
            "run_id": f"{name}-hellaswag-{int(time.time() * 1000)}",
            "timestamp": common.now_iso(), "git_sha": common.git_sha(),
            "variant": name, "engine": "llama.cpp",
            "n_params": meta["n_params"] if meta else None,
            "file_bytes": meta["file_bytes"] if meta else None,
            "bits_per_weight": (meta["file_bytes"] * 8 / meta["n_params"]
                                if meta and meta["n_params"] else None),
            "prompt_len": cfg["quality"]["ctx"], "batch": 1,
            "kv_type_k": "f16", "kv_type_v": "f16",
            "ttft_ms_median": None, "decode_tok_s_median": None,
            "decode_tok_s_p95": None, "cv": None,
            "load_s_cold": None, "load_s_warm": None,
            "mem_weights_mb": meta["file_bytes"] / 2**20 if meta else None,
            "mem_framework_peak_mb": None, "mem_process_peak_mb": None,
            "ppl": None, "kl_mean": None, "top1_agree": None,
            "task": "hellaswag", "acc": acc, "acc_ci_low": lo,
            "acc_ci_high": hi, "flip_rate": 0.0 if name == ref else flip,
            "status": "ok" if len(correct) >= cfg["quality"]["task_questions"] else "failed",
            "notes": f"n={len(correct)}; bootstrap 2000 resamples seed 1234; ref={ref}",
        }
        common.append_jsonl(common.RAW / "quality.jsonl", row)
        print(f"{name}: acc={acc:.2f}% CI=[{lo:.2f},{hi:.2f}] flip={flip}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--variant")
    p.add_argument("--questions", type=int, default=200)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--ctx", type=int, default=1024)
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if args.summarize:
        return summarize()
    if not args.variant:
        p.error("--variant is required unless --summarize is used")
    return run_variant(args.variant, args.questions, args.threads, args.ctx)


if __name__ == "__main__":
    raise SystemExit(main())
