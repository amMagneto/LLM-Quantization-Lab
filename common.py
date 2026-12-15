"""Shared helpers for QuantLab. All paths resolve relative to the repo root."""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import psutil
import yaml

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "results" / "raw"
LOGS = ROOT / "logs"
SANITY = ROOT / "results" / "sanity"
REPORT = ROOT / "results" / "report"

# The pinned source tree ships gguf-py; use it without installing into the venv.
_GGUF_PY = ROOT / "vendor" / "llama.cpp-src" / "llama.cpp-b13171" / "gguf-py"
if _GGUF_PY.exists():
    sys.path.insert(0, str(_GGUF_PY))


def load_config() -> dict:
    with (ROOT / "configs" / "variants.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def bin_path(cfg: dict, key: str) -> Path:
    return resolve(cfg["llama_cpp"]["bin_dir"]) / cfg["llama_cpp"]["binaries"][key]


def variant(cfg: dict, name: str) -> dict:
    for v in cfg["variants"]:
        if v["name"] == name:
            return v
    raise KeyError(f"unknown variant {name!r}; have {[v['name'] for v in cfg['variants']]}")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_sha() -> str:
    return os.environ.get("GIT_SHA", "none")


def library_versions() -> dict:
    # Use distribution metadata so result writers do not import torch.
    from importlib import metadata

    def ver(name: str) -> str | None:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    return {
        "python": platform.python_version(),
        "torch": ver("torch"),
        "transformers": ver("transformers"),
        "numpy": ver("numpy"),
        "llama_cpp": os.environ.get("LLAMA_CPP_RELEASE", "b13171"),
    }


def classify_failure(log_text: str) -> str:
    lowered = log_text.lower()
    oom_markers = ("out of memory", "failed to allocate", "ggml_backend_alloc",
                   "cannot allocate memory", "not enough memory")
    return "oom" if any(m in lowered for m in oom_markers) else "failed"


def sha256_file(path: str | Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with resolve(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def valid_gguf(path: str | Path) -> bool:
    try:
        meta = gguf_meta(path)
        return meta["n_params"] > 0 and meta["file_bytes"] > 0
    except Exception:
        return False


def safetensors_ok(path: str | Path) -> bool:
    """Check the safetensors header and that the file is not truncated."""
    import struct

    p = resolve(path)
    try:
        size = p.stat().st_size
        with p.open("rb") as f:
            raw = f.read(8)
            if len(raw) != 8:
                return False
            n = struct.unpack("<Q", raw)[0]
            if n <= 0 or n > 100 * 2**20:
                return False
            header = json.loads(f.read(n))
        end = max((v["data_offsets"][1] for k, v in header.items()
                   if k != "__metadata__"), default=0)
        return end > 0 and size == 8 + n + end
    except Exception:
        return False


def free_disk_gb(path: str | Path = ROOT) -> float:
    import shutil

    return shutil.disk_usage(str(resolve(path))).free / 2**30


def append_jsonl(path: str | Path, row: dict) -> None:
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    p = resolve(path)
    if not p.exists():
        return []
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def tail(path: str | Path, n: int = 25) -> str:
    p = resolve(path)
    if not p.exists():
        return ""
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return ""
    return "\n".join(lines[-n:])


def run_logged(cmd: Iterable[str], log_file: str | Path, timeout: int | None = None,
               env: dict | None = None) -> int:
    log_path = resolve(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    with log_path.open("w", encoding="utf-8", errors="replace") as lf:
        lf.write("CMD: " + " ".join(str(c) for c in cmd) + "\n\n")
        lf.flush()
        try:
            proc = subprocess.run([str(c) for c in cmd], stdout=lf, stderr=subprocess.STDOUT,
                                  text=True, timeout=timeout, env=full_env)
            return proc.returncode
        except subprocess.TimeoutExpired:
            lf.write("\n[TIMEOUT]\n")
            return 124


def run_with_peak_rss(cmd: Iterable[str], log_file: str | Path, interval: float = 0.05,
                      timeout: int | None = None) -> tuple[int, float]:
    """Run a command, log combined output, and sample peak RSS in MB.

    Includes child processes; llama.cpp tools are single-process but llama-server
    style tools may spawn workers.
    """
    log_path = resolve(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(c) for c in cmd]
    peak = 0
    with log_path.open("w", encoding="utf-8", errors="replace") as lf:
        lf.write("CMD: " + " ".join(cmd) + "\n\n")
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
        me = psutil.Process(proc.pid)
        deadline = time.monotonic() + timeout if timeout else None
        while proc.poll() is None:
            try:
                rss = me.memory_info().rss
                for child in me.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except psutil.Error:
                        pass
                peak = max(peak, rss)
            except psutil.Error:
                pass
            if deadline and time.monotonic() > deadline:
                proc.kill()
                return 124, peak / 2**20
            time.sleep(interval)
        return proc.wait(), peak / 2**20


def extract_jsonl(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


_GGUF_META_CACHE: dict[tuple[str, int, int], dict] = {}


def gguf_meta(path: str | Path) -> dict:
    """Read architecture and size metadata from a GGUF file."""
    from gguf import GGUFReader

    p = resolve(path)
    stat = p.stat()
    cache_key = (str(p), stat.st_size, stat.st_mtime_ns)
    if cache_key in _GGUF_META_CACHE:
        return dict(_GGUF_META_CACHE[cache_key])
    reader = GGUFReader(str(p))
    fields = reader.fields

    def get(key: str, default: Any = None) -> Any:
        field = fields.get(key)
        if field is None:
            return default
        try:
            return field.contents()
        except Exception:
            return default

    arch = str(get("general.architecture", "unknown"))
    n_params = int(get("general.parameter_count", 0) or 0)
    if n_params <= 0:
        # gguf-py exposes n_elements as a property in this version.
        n_params = sum(int(t.n_elements() if callable(t.n_elements) else t.n_elements)
                       for t in reader.tensors)
    n_vocab = int(get(f"{arch}.vocab_size", 0) or 0)
    if n_vocab <= 0:
        tok = fields.get("tokenizer.ggml.tokens")
        n_vocab = len(tok.data) if tok is not None else 0

    n_layer = int(get(f"{arch}.block_count", 0) or 0)
    n_head = int(get(f"{arch}.attention.head_count", 0) or 0)
    n_embd = int(get(f"{arch}.embedding_length", 0) or 0)
    kv_raw = get(f"{arch}.attention.head_count_kv", 0)
    if isinstance(kv_raw, (list, tuple)):
        kv_heads = [int(x) for x in kv_raw]
    else:
        kv_heads = [int(kv_raw or 0)] * max(n_layer, 1)
    head_dim = n_embd // n_head if n_head else 0
    kv_bytes_per_token_f16 = sum(2 * h * head_dim * 2 for h in kv_heads)

    meta = {
        "arch": arch,
        "n_params": n_params,
        "n_vocab": n_vocab,
        "n_layer": n_layer,
        "n_head": n_head,
        "n_head_kv": kv_heads[0] if kv_heads else 0,
        "n_embd": n_embd,
        "head_dim": head_dim,
        "file_bytes": p.stat().st_size,
        "kv_bytes_per_token_f16": kv_bytes_per_token_f16,
    }
    _GGUF_META_CACHE[cache_key] = dict(meta)
    return meta


def parse_load_time(text: str) -> float | None:
    m = re.search(r"load time\s*=\s*([\d.]+)\s*ms", text)
    return float(m.group(1)) / 1000.0 if m else None


def parse_ppl(text: str) -> float | None:
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)", text)
    return float(m.group(1)) if m else None


def parse_kl(text: str) -> tuple[float | None, float | None]:
    mean = re.search(r"Mean\s+KLD:\s*([\d.]+)", text)
    top1 = re.search(r"Same top p:\s*([\d.]+)", text)
    return (float(mean.group(1)) if mean else None,
            float(top1.group(1)) if top1 else None)


def chosen_threads(cfg: dict) -> int:
    p = ROOT / "results" / "chosen_threads.json"
    if p.exists():
        try:
            return int(json.loads(p.read_text())["threads"])
        except Exception:
            pass
    return 6


def stage_times() -> list[dict]:
    return read_jsonl(RAW / "stage_times.jsonl")


def record_stage(stage: str, event: str) -> None:
    append_jsonl(RAW / "stage_times.jsonl", {"ts": now_iso(), "stage": stage, "event": event})


def time_budget_table(cfg: dict, current: str | None = None) -> str:
    """Render planned vs actual minutes per stage from the append-only log."""
    alloc = cfg["budget"]["allocations"]
    total = cfg["budget"]["total_minutes"]
    begins: dict[str, str] = {}
    acc: dict[str, float] = {}
    for row in stage_times():
        s = row.get("stage")
        if row.get("event") == "start":
            begins[s] = row["ts"]
        elif row.get("event") == "end" and s in begins:
            try:
                t0 = datetime.fromisoformat(begins.pop(s))
                t1 = datetime.fromisoformat(row["ts"])
                acc[s] = acc.get(s, 0.0) + (t1 - t0).total_seconds() / 60.0
            except ValueError:
                pass
    spent = sum(acc.values())
    lines = [
        "| stage | planned min | actual min | remaining |",
        "|---|---:|---:|---:|",
    ]
    remaining = total - spent
    for s, planned in alloc.items():
        mark = " *" if s == current else ""
        lines.append(f"| {s}{mark} | {planned} | {acc.get(s, 0.0):.1f} | {remaining:.1f} |")
    lines.append(f"| **total** | {total} | {spent:.1f} | **{remaining:.1f}** |")
    return "\n".join(lines)


def print_time_budget(cfg: dict, current: str | None = None) -> None:
    print("\n" + time_budget_table(cfg, current) + "\n", flush=True)


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 2**20
