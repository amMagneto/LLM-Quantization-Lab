"""Measure practical copy bandwidth and build the decode roofline table.

The copy loop uses ctypes.memmove across N threads (ctypes releases the GIL),
which is a simple STREAM-like proxy for the streaming reads decode performs.

Outputs:
    results/raw/bandwidth.jsonl
    results/report/roofline.csv
    results/report/roofline.md
"""

from __future__ import annotations

import csv
import ctypes
import gc
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import common  # noqa: E402


def copy_bandwidth(array_mb: int, threads: int, reps: int) -> dict:
    size = int(array_mb) * 2**20
    src = ctypes.create_string_buffer(size)
    dst = ctypes.create_string_buffer(size)
    src_addr = ctypes.addressof(src)
    dst_addr = ctypes.addressof(dst)
    barrier = threading.Barrier(threads)
    errors: list[BaseException] = []

    def worker(offset: int, length: int) -> None:
        try:
            barrier.wait()
            ctypes.memmove(dst_addr + offset, src_addr + offset, length)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def one_pass() -> None:
        chunk = size // threads
        workers = []
        for i in range(threads):
            start = i * chunk
            length = chunk if i < threads - 1 else size - start
            t = threading.Thread(target=worker, args=(start, length))
            t.start()
            workers.append(t)
        for t in workers:
            t.join()
        if errors:
            raise errors[0]

    one_pass()  # warm pages and thread pool

    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        one_pass()
        times.append(time.perf_counter() - t0)
    best = min(times)
    med = statistics.median(times)
    gbps_best = 2.0 * size / best / 1e9
    gbps_med = 2.0 * size / med / 1e9
    sd = statistics.pstdev(times)
    del src, dst
    gc.collect()
    return {"method": "memmove_copy_read_plus_write", "threads": threads,
            "array_mb": array_mb, "reps": reps,
            "best_gbps": gbps_best, "median_gbps": gbps_med,
            "cv": sd / med if med else None,
            "seconds": times}


def band_sentence(util: float, bpw: float | None) -> str:
    if util > 1.05:
        return ("Outlier: measured decode is above the copy-bandwidth ceiling. "
                "The copy loop likely understates sustained read bandwidth (page locality, "
                "OS-cached weights), so treat the ceiling as a lower bound.")
    if util < 0.5:
        return ("Outlier: less than half of the bandwidth ceiling is used. "
                "Per-token overhead (attention over KV, dequantization, sampling, thread sync) "
                "dominates the cost of streaming the weights.")
    if util < 0.7:
        return ("Below the roofline: weight streaming is a limit, but dequantization "
                "and attention add visible overhead.")
    if util <= 1.05:
        return ("Near the roofline: weight streaming is a first-order limit, with the "
                "usual attention and sampling overhead.")
    return "No interpretation."


def latest_speed() -> dict[str, dict]:
    rows = [r for r in common.read_jsonl(common.RAW / "speed.jsonl")
            if r.get("status") == "ok" and r.get("decode_tok_s_median") is not None]
    best: dict[str, dict] = {}
    for r in rows:
        name = r["variant"]
        length = int(r.get("prompt_len") or 0)
        if name not in best or length > int(best[name].get("prompt_len") or 0):
            best[name] = r
    return best


def main() -> int:
    cfg = common.load_config()
    array_mb = int(cfg["roofline"]["bandwidth_array_mb"])
    reps = int(cfg["roofline"]["bandwidth_repeats"])
    thread_choices = sorted({1, common.chosen_threads(cfg)})

    rows = []
    for threads in thread_choices:
        print(f"bandwidth: copy {array_mb} MiB with {threads} threads x {reps}")
        result = copy_bandwidth(array_mb, threads, reps)
        row = {"ts": common.now_iso(), **{k: v for k, v in result.items() if k != "seconds"},
               "seconds": [round(x, 4) for x in result["seconds"]]}
        common.append_jsonl(common.RAW / "bandwidth.jsonl", row)
        rows.append(row)
        print(f"  best={result['best_gbps']:.2f} GB/s median={result['median_gbps']:.2f} GB/s")

    headline = max(rows, key=lambda r: r["best_gbps"])
    bandwidth_gbs = headline["best_gbps"]
    bandwidth_bytes_s = bandwidth_gbs * 1e9

    speeds = latest_speed()
    if not speeds:
        print("no speed rows; roofline table not written", file=sys.stderr)
        return 1

    f16v = common.variant(cfg, "f16")
    f16_meta = common.gguf_meta(common.resolve(f16v["path"]))
    kv_per_token = f16_meta["kv_bytes_per_token_f16"]
    decode_tokens = int(cfg["bench"]["decode_tokens"])

    out_rows = []
    for name, r in sorted(speeds.items()):
        length = int(r.get("prompt_len") or 0)
        ctx = length + decode_tokens // 2
        if r.get("engine") == "hf" and r.get("mem_weights_mb"):
            weight_bytes = float(r["mem_weights_mb"]) * 2**20
        elif r.get("file_bytes"):
            weight_bytes = float(r["file_bytes"])
        else:
            continue
        kv_bytes = kv_per_token * ctx
        ceiling = bandwidth_bytes_s / (weight_bytes + kv_bytes)
        measured = float(r["decode_tok_s_median"])
        util = measured / ceiling if ceiling else float("nan")
        bpw = r.get("bits_per_weight")
        out_rows.append({
            "variant": name, "engine": r.get("engine"), "prompt_len": length,
            "effective_ctx": ctx, "weight_bytes": round(weight_bytes, 1),
            "bpw": round(bpw, 3) if bpw is not None else None,
            "kv_bytes_per_token": kv_per_token, "kv_bytes_at_ctx": kv_bytes,
            "bandwidth_gbps": round(bandwidth_gbs, 3),
            "ceiling_tok_s": round(ceiling, 3),
            "measured_tok_s": round(measured, 3),
            "utilization": round(util, 3),
            "notes": band_sentence(util, bpw),
        })

    report = ROOT / "results" / "report"
    report.mkdir(parents=True, exist_ok=True)
    csv_path = report / "roofline.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    lines = [
        "# Roofline: measured vs ceiling decode throughput",
        "",
        f"Measured copy bandwidth: {bandwidth_gbs:.2f} GB/s "
        f"({headline['threads']} threads, {array_mb} MiB buffer, best of {reps}).",
        "Ceiling = bandwidth / (weight_bytes + kv_bytes_per_token * effective_ctx),",
        "with effective_ctx = prompt_len + decode_tokens/2 and f16 KV.",
        "",
        "| variant | bpw | weights MB | ceiling tok/s | measured tok/s | utilization |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in out_rows:
        lines.append(f"| {r['variant']} | "
                     f"{(r['bpw'] or 0):.2f} | "
                     f"{r['weight_bytes'] / 2**20:.1f} | {r['ceiling_tok_s']:.2f} | "
                     f"{r['measured_tok_s']:.2f} | {r['utilization']:.2f} |")
    lines += ["", "## Interpretation", ""]
    for r in out_rows:
        lines.append(f"- **{r['variant']}** (utilization {r['utilization']:.2f}): {r['notes']}")
    (report / "roofline.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"headline bandwidth {bandwidth_gbs:.2f} GB/s -> {csv_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
