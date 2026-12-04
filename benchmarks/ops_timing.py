"""Operational timing benchmarks: what a cross-process query cache could save, and real file-watcher latency.

Kept separate from run_benchmarks.py; registered there as the sections `cold-cli` and `watcher`."""

from __future__ import annotations

import os
import statistics as st
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

QUERIES = ["authentication architecture", "backup restore remap", "dedup layout key", "conflict detection memory",
           "watcher debounce events", "lsp references python", "vector backend sqlite-vec", "assemble budget profile"]


def _cli(ws: Path, *args: str) -> float:
    env = dict(os.environ, PYTHONUTF8="1", CG_TOKENS__TIKTOKEN_MODE="off")
    t = time.perf_counter()
    r = subprocess.run([sys.executable, "-m", "context_gateway", "--workspace", str(ws), *args], capture_output=True,
                       text=True, env=env, cwd=ws, timeout=300)
    if r.returncode:
        raise RuntimeError(f"{args} failed: {r.stderr[-300:]}")
    return time.perf_counter() - t


def bench_cold_cli(work: Path, root: Path) -> dict[str, Any]:
    """One-shot `search` processes vs the same search inside a warm process (cache miss and cache hit).

    A cross-process cache could only remove the retrieval share of a one-shot run; this measures that share."""
    from context_gateway.config import Settings
    from context_gateway.services import Services

    ws = work / "cold_cli_ws"
    if not (ws / ".context-gateway" / "gateway.db").exists():
        ws.mkdir(parents=True, exist_ok=True)
        for rel in ("src", "docs", "README.md", "ARCHITECTURE.md", "PROJECT_STATE.md", "pyproject.toml"):
            src = root / rel
            if src.is_dir():
                import shutil
                shutil.copytree(src, ws / rel, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            elif src.exists():
                (ws / rel).write_bytes(src.read_bytes())
        _cli(ws, "init")
    noop = [_cli(ws, "project", "list") for _ in range(5)]
    cold = [_cli(ws, "search", q) for q in QUERIES]
    svc = Services(Settings.model_validate({"storage": {"data_dir": str(ws / ".context-gateway")},
                                            "tokens": {"tiktoken_mode": "off"}}), ws)
    try:
        pid = svc.projects.list()[0]["project_id"]
        svc.search(pid, "warm up", limit=10)
        miss, hit = [], []
        for q in QUERIES:
            t = time.perf_counter()
            svc.search(pid, q, limit=10)
            miss.append(time.perf_counter() - t)
            t = time.perf_counter()
            assert svc.search(pid, q, limit=10).cache_hit
            hit.append(time.perf_counter() - t)
    finally:
        svc.close()
    cold_med, noop_med, miss_med = st.median(cold), st.median(noop), st.median(miss)
    return {"noop_cli_s": round(noop_med, 3), "cold_search_cli_s": round(cold_med, 3),
            "warm_miss_ms": round(miss_med * 1000, 1), "warm_hit_ms": round(st.median(hit) * 1000, 2),
            "retrieval_share_of_cold_run": round(miss_med / cold_med, 3),
            "max_saving_of_cross_process_cache_s": round(miss_med, 3),
            "non_retrieval_overhead_s": round(cold_med - noop_med - miss_med, 3)}


def bench_watcher(work: Path, debounce_s: float = 0.3) -> dict[str, Any]:
    """Real watchdog: write-to-searchable delay for single writes, and runs needed for a burst of 200 writes."""
    from context_gateway.config import Settings
    from context_gateway.indexing.watcher import ProjectWatcher
    from context_gateway.services import Services

    def word(i: int) -> str:
        return "wq" + "".join(chr(97 + (i // 26 ** k) % 26) for k in range(4))

    def present(svc: Services, name: str) -> bool:
        return any(c.path.endswith(name) for c in svc.search("w", "def " + name.split(".")[0], limit=5, mode="lexical").items)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True, dir=work) as tmp:
        root = Path(tmp) / "repo"
        root.mkdir()
        (root / "seed.py").write_text("def seed():\n    return 1\n")
        svc = Services(Settings.model_validate({"storage": {"data_dir": str(Path(tmp) / "data")},
                                                "tokens": {"tiktoken_mode": "off"}}), root)
        try:
            svc.projects.register(str(root), project_id="w")
            svc.index("w")
            w = ProjectWatcher(svc, "w", debounce_s=debounce_s)
            w.start()
            try:
                time.sleep(0.5)
                lat = []
                for i in range(8):
                    name = f"{word(i + 1000)}.py"
                    t = time.perf_counter()
                    (root / name).write_text(f"def {word(i + 1000)}():\n    return {i}\n")
                    while time.perf_counter() - t < 10 and not present(svc, name):
                        time.sleep(0.02)
                    lat.append(time.perf_counter() - t)
                    time.sleep(debounce_s + 0.3)
                before = w.runs
                for i in range(200):
                    (root / f"{word(i)}.py").write_text(f"def {word(i)}():\n    return {i}\n")
                    time.sleep(0.005)
                time.sleep(debounce_s + 2.5)
                found = sum(present(svc, f"{word(i)}.py") for i in range(200))
                return {"debounce_s": debounce_s, "single_write_median_s": round(st.median(lat), 2),
                        "single_write_max_s": round(max(lat), 2), "burst_writes": 200, "burst_index_runs": w.runs - before,
                        "burst_files_indexed": found, "errors": w.errors}
            finally:
                w.stop()
        finally:
            svc.close()
