"""Reproducible benchmarks for the Context Gateway (SPEC section 9).

    python benchmarks/run_benchmarks.py                      # everything
    python benchmarks/run_benchmarks.py --only latency,memory
    python benchmarks/run_benchmarks.py --out benchmarks/results/latest.json

Everything runs offline against COPIES of the corpora in a scratch directory (default logs/bench), so nothing
outside that directory is modified. Numbers are measured on whatever machine runs this script and are written to
the --out JSON together with the machine description; nothing is hard-coded. Token figures are ESTIMATES: the
gateway counter is the chars/4 heuristic here (tiktoken_mode=off) and, when the tiktoken encoding can be loaded
(it is downloaded once into TIKTOKEN_CACHE_DIR), an independent tiktoken cl100k_base count is reported next to it.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import ctypes
import json
import os
import platform
import random
import re
import shutil
import sqlite3
import statistics
import sys
import sysconfig
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / "logs" / "tiktoken-cache"))

from mcp import Client  # noqa: E402
from mcp.client.stdio import StdioServerParameters  # noqa: E402

from context_gateway import __version__  # noqa: E402
from context_gateway.assembly.engine import AssembleRequest  # noqa: E402
from context_gateway.assembly.receipts import RANK  # noqa: E402
from context_gateway.config import Settings  # noqa: E402
from context_gateway.server.app import build_server  # noqa: E402
from context_gateway.services import Services  # noqa: E402
from context_gateway.tokens.counter import TokenCounter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jsrefs_eval  # noqa: E402
import lsp_warm  # noqa: E402
import ops_timing  # noqa: E402
import refs_eval  # noqa: E402
import secondary_eval  # noqa: E402
import vector_index_eval  # noqa: E402

# --------------------------------------------------------------------------------------------- corpora
STDLIB = Path(sysconfig.get_paths()["stdlib"])
SELF_COPY = ["src", "docs/SPEC.md", "README.md", "PROJECT_STATE.md", "ARCHITECTURE.md", "CONTRIBUTING.md", "pyproject.toml", "config.example.yaml"]
STDLIB_IGNORE = ("test", "tests", "site-packages", "idlelib", "__pycache__", "turtledemo", "lib2to3", "ensurepip")

# task -> source files a human would open to do it (hand-labelled before running)
SELF_TASKS: list[tuple[str, list[str]]] = [
    ("enforce the token budget when assembling a context package and degrade content before omitting it", ["assembly/engine.py"]),
    ("detect conflicting architectural decisions between memories", ["memory/conflicts.py", "memory/engine.py"]),
    ("prevent path traversal outside the project root", ["security/paths.py"]),
    ("redact secrets and API keys from indexed content", ["security/secrets.py"]),
    ("wrap retrieved content as untrusted data to resist prompt injection", ["security/untrusted.py"]),
    ("incremental indexing detects changed files by content hash", ["indexing/indexer.py"]),
    ("split source files into chunks at function and class boundaries", ["indexing/chunker.py"]),
    ("respect gitignore and skip node_modules when scanning files", ["indexing/scanner.py"]),
    ("extract python symbols from source code with ast", ["code/symbols.py"]),
    ("context receipts recording which items were delivered to the coordinator", ["assembly/receipts.py"]),
    ("usage analytics and estimated token savings", ["analytics/usage.py"]),
    ("feature hashing embedding provider and fallback when a provider is unavailable", ["embeddings/hashing.py", "embeddings/service.py", "embeddings/providers.py"]),
    ("backup and restore the sqlite database", ["storage/backup.py"]),
    ("scope every query by project id to prevent cross project leakage", ["storage/scope.py"]),
    ("file watcher debounce triggers reindex", ["indexing/watcher.py"]),
    ("hybrid ranking combining keyword and semantic scores with recency", ["retrieval/engine.py"]),
    ("load yaml configuration with environment variable overrides", ["config.py"]),
    ("deduplicate near duplicate text using shingle similarity", ["assembly/dedup.py"]),
]
SELF_PREFIX = "src/context_gateway/"

# overlapping task pairs for the "previous context" benchmark (package A is delivered first, then B is requested)
DEDUP_PAIRS = [
    ("enforce the token budget when assembling a context package", "how does the assembler reserve headroom and degrade content to fit the token budget"),
    ("context receipts recording delivered items", "how are previously delivered context items tracked in receipts and compared by hash"),
    ("incremental indexing detects changed files", "how does the indexer decide a file is unchanged and skip it during reindexing"),
    ("detect conflicting decisions between memories", "how are contradictory memories and conflicts detected and resolved"),
    ("usage analytics token savings estimate", "how are estimated token savings computed against a baseline"),
    ("path traversal protection", "how are paths resolved and validated against the project root"),
]

# query -> path prefixes/fragments where the answer lives (stdlib), for a hit@5 probe; [] = latency only
STDLIB_QUERIES: list[tuple[str, list[str]]] = [
    ("defaultdict", ["collections/__init__"]), ("namedtuple", ["collections/__init__"]), ("ThreadPoolExecutor", ["concurrent/futures/thread"]),
    ("json decoder", ["json/decoder"]), ("urlparse", ["urllib/parse"]), ("argparse add_argument", ["argparse"]),
    ("subprocess Popen", ["subprocess"]), ("logging handler", ["logging/"]), ("datetime timedelta", ["datetime", "_pydatetime"]),
    ("re compile", ["re/"]),
    ("parse command line arguments", ["argparse", "optparse", "getopt"]), ("send an http request", ["http/client", "urllib/request"]),
    ("read a csv file", ["csv"]), ("compute sha256 hash of a file", ["hashlib"]),
    ("run a function in a thread pool", ["concurrent/futures/thread", "multiprocessing/pool"]),
    ("serialize object to json", ["json/"]), ("walk a directory tree", ["os", "pathlib", "shutil"]),
    ("format a datetime as iso string", ["datetime", "_pydatetime"]), ("compare two files", ["filecmp", "difflib"]),
    ("create a temporary directory", ["tempfile"]),
    ("def parse_args", []), ("class Thread", ["threading"]), ("import os path join", []), ("raise ValueError invalid literal", []),
    ("sqlite3 connect cursor execute", ["sqlite3"]), ("zip archive extract", ["zipfile", "shutil"]),
    ("regular expression substitution", ["re/"]), ("heap priority queue", ["heapq", "queue"]),
    ("decimal rounding", ["decimal", "_pydecimal"]), ("xml element tree parse", ["xml/etree"]),
]


# --------------------------------------------------------------------------------------------- helpers
def pct(vals: list[float], p: float) -> float | None:
    s = sorted(vals)
    if not s:
        return None
    k = (len(s) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def lat(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "mean_ms": round(statistics.fmean(vals), 2), "p50_ms": round(pct(vals, 50) or 0, 2),
            "p95_ms": round(pct(vals, 95) or 0, 2), "max_ms": round(max(vals), 2)}


def _dist_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def machine() -> dict[str, Any]:
    ram = None
    try:
        class MEM(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MEM()
        m.dwLength = ctypes.sizeof(MEM)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))  # type: ignore[attr-defined]
        ram = round(m.ullTotalPhys / 2**30, 1)
    except Exception:
        pass
    return {"platform": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(), "ram_gb": ram,
            "python": platform.python_version(), "sqlite": sqlite3.sqlite_version, "gateway": __version__,
            "mcp_sdk": _dist_version("mcp"), "tiktoken": _dist_version("tiktoken")}


def independent_counter() -> TokenCounter | None:
    c = TokenCounter(mode="auto")
    return c if c.uses_tiktoken else None


def prepare_corpus(name: str, work: Path) -> Path:
    dest = work / f"corpus-{name}"
    if dest.exists():
        shutil.rmtree(dest)
    if name == "self":
        dest.mkdir(parents=True)
        for rel in SELF_COPY:
            src = ROOT / rel
            if src.is_dir():
                shutil.copytree(src, dest / rel, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            elif src.is_file():
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest / rel)
    elif name == "stdlib":
        shutil.copytree(STDLIB, dest, ignore=shutil.ignore_patterns(*STDLIB_IGNORE, "*.pyc", "*.pyd", "*.dll", "*.exe", "*.pem", "*.zip"))
    else:
        raise ValueError(name)
    return dest


def make_services(work: Path, name: str, *, tiktoken_mode: str = "off", **sections: dict[str, Any]) -> Services:
    data = work / f"data-{name}"
    if data.exists():
        shutil.rmtree(data)
    settings = Settings.model_validate({"storage": {"data_dir": str(data)}, "tokens": {"tiktoken_mode": tiktoken_mode}, **sections})
    return Services(settings, work)


def _count(x: Any) -> int:
    return len(x) if isinstance(x, (list, tuple, set, dict)) else int(x or 0)


def index_corpus(svc: Services, corpus: Path, pid: str) -> dict[str, Any]:
    svc.projects.register(str(corpus), project_id=pid)
    t_embed = [0.0]
    real = svc.embeddings.embed

    def timed(*a: Any, **k: Any) -> Any:
        t = time.perf_counter()
        try:
            return real(*a, **k)
        finally:
            t_embed[0] += time.perf_counter() - t

    svc.embeddings.embed = timed  # type: ignore[method-assign]
    t0 = time.perf_counter()
    rep = svc.index(pid)
    wall = time.perf_counter() - t0
    svc.embeddings.embed = real  # type: ignore[method-assign]
    svc.db.checkpoint()
    src_bytes = svc.db.scalar("SELECT COALESCE(SUM(size),0) FROM sources WHERE project_id=? AND status='indexed'", (pid,), 0)
    return {
        "files_indexed": rep.indexed, "files_seen": rep.files_seen, "skipped": _count(rep.skipped), "errors": _count(rep.errors),
        "source_mb": round(src_bytes / 1e6, 2), "chunks": rep.chunks_written, "symbols": rep.symbols_written,
        "tokens_estimate": rep.tokens_indexed, "wall_s": round(wall, 2), "of_which_embedding_s": round(t_embed[0], 2),
        "files_per_s": round(rep.indexed / wall, 1) if wall else None, "mb_per_s": round(src_bytes / 1e6 / wall, 2) if wall else None,
        "db_mb": round(svc.db.path.stat().st_size / 1e6, 2),
    }


def hits(items: list[Any], fragments: list[str]) -> bool:
    for c in items:
        p = (c.path or "").replace("\\", "/")
        if any(p.startswith(f) or ("/" + f) in p for f in fragments):
            return True
    return False


# --------------------------------------------------------------------------------------------- benchmarks
def bench_indexing(work: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("self", "stdlib"):
        corpus = prepare_corpus(name, work)
        svc = make_services(work, f"index-{name}")
        try:
            res: dict[str, Any] = {"cold_full_index": index_corpus(svc, corpus, name)}
            t0 = time.perf_counter()
            rep = svc.index(name)
            res["reindex_nothing_changed"] = {"wall_s": round(time.perf_counter() - t0, 3), "unchanged": rep.unchanged, "updated": rep.updated}
            py = sorted(corpus.rglob("*.py"))
            target = py[len(py) // 2]
            target.write_text(target.read_text(encoding="utf-8", errors="replace") + "\n\ndef benchmark_added_function():\n    return 42\n", encoding="utf-8")
            t0 = time.perf_counter()
            rep = svc.index(name)
            res["reindex_one_file_changed"] = {"wall_s": round(time.perf_counter() - t0, 3), "updated": rep.updated, "unchanged": rep.unchanged}
            for p in py[:25]:
                p.write_text(p.read_text(encoding="utf-8", errors="replace") + "\n# touched\n", encoding="utf-8")
            t0 = time.perf_counter()
            rep = svc.index(name)
            res["reindex_25_files_changed"] = {"wall_s": round(time.perf_counter() - t0, 3), "updated": rep.updated}
            target.write_text(target.read_text(encoding="utf-8", errors="replace") + "\n# again\n", encoding="utf-8")
            t0 = time.perf_counter()
            rep = svc.index(name, paths=[str(target.relative_to(corpus)).replace("\\", "/")])
            res["path_mode_one_file"] = {"wall_s": round(time.perf_counter() - t0, 3), "updated": rep.updated, "unchanged": rep.unchanged}
            out[name] = res
        finally:
            svc.close()
    return out


def bench_latency(work: Path, backend: str = "bruteforce") -> dict[str, Any]:
    corpus = prepare_corpus("stdlib", work)
    svc = make_services(work, "latency-stdlib", embedding={"vector_backend": backend})
    try:
        if svc.embeddings.backend.name != backend:
            raise RuntimeError(svc.embeddings.backend_note)
        info = index_corpus(svc, corpus, "stdlib")
        out: dict[str, Any] = {"corpus": {k: info[k] for k in ("files_indexed", "chunks", "source_mb", "tokens_estimate")}}
        probe = [(q, f) for q, f in STDLIB_QUERIES if f]
        for mode in ("lexical", "semantic", "hybrid"):
            times: list[float] = []
            empty = ok = 0
            for q, _ in STDLIB_QUERIES:
                t0 = time.perf_counter()
                resp = svc.search("stdlib", q, limit=10, mode=mode)
                times.append((time.perf_counter() - t0) * 1000.0)
                empty += 0 if resp.items else 1
            for q, frag in probe:
                ok += hits(svc.search("stdlib", q, limit=5, mode=mode).items, frag)
            out[f"{mode}_first_run"] = {**lat(times), "empty_results": empty, "hit_at_5": f"{ok}/{len(probe)}"}
        warm: list[float] = []
        for q, _ in STDLIB_QUERIES:
            t0 = time.perf_counter()
            svc.search("stdlib", q, limit=10, mode="hybrid")
            warm.append((time.perf_counter() - t0) * 1000.0)
        out["hybrid_repeat_run_cache_warm"] = lat(warm)
        asm: list[float] = []
        for q, _ in STDLIB_QUERIES[10:20]:
            t0 = time.perf_counter()
            svc.assemble("stdlib", AssembleRequest(task=q, profile="coding", budget=4000))
            asm.append((time.perf_counter() - t0) * 1000.0)
        out["assemble_4000_tokens"] = lat(asm)
        out["vector_backend"] = backend
        out["note"] = ("first_run = first time each query is seen by this process (the semantic/hybrid numbers include embedding "
                       "the query and an exact cosine scan over stored vectors); hit_at_5 is a coarse sanity probe")
        return out
    finally:
        svc.close()


def bench_packages(work: Path, ind: TokenCounter | None, *, min_relevance: float | None = None,
                   strategy: str = "fill") -> dict[str, Any]:
    corpus = prepare_corpus("self", work)
    svc = make_services(work, f"package-self-{strategy}", assembly={} if min_relevance is None else {"min_relevance": min_relevance})
    pid = "self"
    try:
        info = index_corpus(svc, corpus, pid)
        full_repo = int(svc.db.scalar("SELECT SUM(token_count) FROM sources WHERE project_id=? AND status='indexed'", (pid,), 0))
        file_tokens = {r["path"]: int(r["token_count"]) for r in svc.db.query("SELECT path, token_count FROM sources WHERE project_id=?", (pid,))}
        out: dict[str, Any] = {"corpus": {"files": info["files_indexed"], "full_repo_tokens_estimate": full_repo}, "budgets": {}}
        mean = statistics.fmean
        for budget in (2000, 4000, 8000):
            rows = []
            for task, gold_rel in SELF_TASKS:
                gold = [SELF_PREFIX + g for g in gold_rel]
                res = svc.assemble(pid, AssembleRequest(task=task, profile="coding", budget=budget, strategy=strategy))
                body = {s.cand.path for s in res.placed if s.cand.kind != "memory" and s.cand.path and s.rep != "reference"}
                anyp = {s.cand.path for s in res.placed if s.cand.kind != "memory" and s.cand.path}
                top5 = {c.path for c in svc.search(pid, task, limit=5).items}
                rows.append({
                    "package_tokens": res.budget["used"], "independent_tokens": ind.count(res.text) if ind else None,
                    "utilization": res.budget["utilization"], "items": len(res.placed),
                    "low_marginal_value": sum(o["reason"] == "low_marginal_value" for o in res.omitted),
                    "selected_files_tokens": sum(file_tokens.get(p, 0) for p in anyp),
                    "gold_files_whole_tokens": sum(file_tokens.get(g, 0) for g in gold),
                    "gold_in_package_content": sum(g in body for g in gold) / len(gold), "gold_in_package_any": sum(g in anyp for g in gold) / len(gold),
                    "any_gold_in_content": any(g in body for g in gold), "any_gold_in_search_top5": any(g in top5 for g in gold),
                    "within_budget": res.budget["within_budget"],
                })
            n = len(rows)
            out["budgets"][str(budget)] = {
                "tasks": n,
                "mean_package_tokens": round(mean(r["package_tokens"] for r in rows)),
                "mean_utilization_of_usable": round(mean(r["utilization"] for r in rows), 3),
                "tasks_below_80pct_of_usable": f"{sum(r['utilization'] < 0.8 for r in rows)}/{n}",
                "mean_items_placed": round(mean(r["items"] for r in rows), 1),
                "mean_items_left_out_low_marginal_value": round(mean(r["low_marginal_value"] for r in rows), 1),
                "mean_independent_tokens": round(mean(r["independent_tokens"] for r in rows)) if ind else None,
                "package_pct_of_full_repo": round(100 * mean(r["package_tokens"] for r in rows) / full_repo, 2),
                "mean_selected_files_tokens": round(mean(r["selected_files_tokens"] for r in rows)),
                "package_vs_selected_files_whole_pct": round(100 * mean(r["package_tokens"] / r["selected_files_tokens"] for r in rows if r["selected_files_tokens"]), 1),
                "mean_gold_files_whole_tokens": round(mean(r["gold_files_whole_tokens"] for r in rows)),
                "package_vs_gold_files_whole_pct": round(100 * mean(r["package_tokens"] / r["gold_files_whole_tokens"] for r in rows if r["gold_files_whole_tokens"]), 1),
                "gold_file_recall_as_content": round(mean(r["gold_in_package_content"] for r in rows), 3),
                "gold_file_recall_any_form_incl_pointers": round(mean(r["gold_in_package_any"] for r in rows), 3),
                "tasks_with_a_gold_file_as_content": f"{sum(r['any_gold_in_content'] for r in rows)}/{n}",
                "tasks_with_a_gold_file_in_search_top5": f"{sum(r['any_gold_in_search_top5'] for r in rows)}/{n}",
                "within_budget": f"{sum(bool(r['within_budget']) for r in rows)}/{n}",
            }
        out["min_relevance"] = svc.settings.assembly.min_relevance
        out["strategy"] = strategy
        if strategy == "compact":
            out["compact_relative_floor"] = svc.settings.assembly.compact_relative_floor
            out["compact_min_novelty"] = svc.settings.assembly.compact_min_novelty
        out["note"] = ("package_tokens is the gateway's own estimate of the assembled text; 'selected files whole' is what an agent would "
                       "spend reading in full every file the package drew from; 'gold files' were hand-labelled per task")
        return out
    finally:
        svc.close()


def bench_secondary(work: Path) -> dict[str, Any]:
    """fill vs compact on secondary evidence (callers, tests, docs) next to the 18 primary-file labels. The corpus adds
    tests/ to the usual 'self' corpus so the test labels are reachable; the default strategy is changed only on this evidence."""
    corpus = work / "corpus-selfsec"
    if corpus.exists():
        shutil.rmtree(corpus)
    prepare_corpus("self", work)
    shutil.copytree(work / "corpus-self", corpus)
    shutil.copytree(ROOT / "tests", corpus / "tests", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    out: dict[str, Any] = {"strategies": {}}
    for strategy, floor, novelty in (("fill", None, None), ("compact", None, None), ("compact", 0.3, 0.15), ("compact", 0.4, 0.2),
                                     ("compact", 0.0, 0.0)):
        tag = strategy if floor is None else f"compact(floor={floor},novelty={novelty})"
        svc = make_services(work, f"secondary-{tag}", assembly={} if floor is None else
                            {"compact_relative_floor": floor, "compact_min_novelty": novelty})
        try:
            info = index_corpus(svc, corpus, "self")
            out["files_indexed"] = info["files_indexed"]
            out["strategies"][tag] = secondary_eval.evaluate(svc, "self", SELF_TASKS, SELF_PREFIX, strategy=strategy)
        finally:
            svc.close()
    out["labels"] = {c: sum(len(s[c]) for s in secondary_eval.SECONDARY) for c in secondary_eval.CLASSES}
    out["note"] = ("labels were written by hand before the run; recall is file-level (a labelled file counts when any of it is "
                   "delivered); 'any' also counts reference pointers")
    return out


def bench_compact_sweep(work: Path) -> dict[str, Any]:
    """Size vs gold-file retention of the compact strategy across gate settings (0/0 disables both gates)."""
    corpus = prepare_corpus("self", work)
    out: dict[str, Any] = {"settings": {}}
    for floor, novelty in ((0.0, 0.0), (0.4, 0.2), (0.5, 0.3), (0.6, 0.4), (0.7, 0.5)):
        svc = make_services(work, f"compact-sweep-{floor}-{novelty}",
                            assembly={"compact_relative_floor": floor, "compact_min_novelty": novelty})
        try:
            index_corpus(svc, corpus, "self")
            row: dict[str, Any] = {}
            for budget in (4000, 8000):
                toks, recall, any_gold = [], [], 0
                for task, gold_rel in SELF_TASKS:
                    gold = [SELF_PREFIX + g for g in gold_rel]
                    res = svc.assemble("self", AssembleRequest(task=task, profile="coding", budget=budget, strategy="compact"))
                    body = {s.cand.path for s in res.placed if s.cand.kind != "memory" and s.cand.path and s.rep != "reference"}
                    toks.append(res.budget["used"])
                    recall.append(sum(g in body for g in gold) / len(gold))
                    any_gold += any(g in body for g in gold)
                row[str(budget)] = {"mean_package_tokens": round(statistics.fmean(toks)),
                                    "gold_file_recall_as_content": round(statistics.fmean(recall), 3),
                                    "tasks_with_a_gold_file_as_content": f"{any_gold}/{len(SELF_TASKS)}"}
            out["settings"][f"floor={floor},novelty={novelty}"] = row
        finally:
            svc.close()
    out["note"] = ("gold recall is file-level: it shows whether the hand-labelled file is delivered, not whether secondary "
                   "context (callers, docs, tests) that a stricter gate drops was needed")
    return out


def bench_budget_compliance(work: Path, ind: TokenCounter | None) -> dict[str, Any]:
    budgets = (200, 500, 1000, 2000, 4000, 8000, 16000, 32000)
    out: dict[str, Any] = {"budgets": list(budgets)}

    def run(svc: Services, pid: str, tasks: list[str]) -> dict[str, Any]:
        total = within_own = within_ind = within_ind_usable = 0
        worst_own = worst_ind = 0.0
        for t in tasks:
            for b in budgets:
                res = svc.assemble(pid, AssembleRequest(task=t, profile="coding", budget=b))
                total += 1
                within_own += bool(res.budget["within_budget"]) and res.budget["used"] <= b
                worst_own = max(worst_own, res.budget["used"] / b)
                if ind:
                    n = ind.count(res.text)
                    within_ind += n <= b
                    within_ind_usable += n <= res.budget["usable"]
                    worst_ind = max(worst_ind, n / b)
        r: dict[str, Any] = {"packages": total, "within_budget_by_gateway_counter": f"{within_own}/{total}",
                             "max_used_over_budget_gateway_counter": round(worst_own, 3)}
        if ind:
            r |= {"within_requested_budget_by_independent_tiktoken": f"{within_ind}/{total}",
                  "within_usable_budget_by_independent_tiktoken": f"{within_ind_usable}/{total}",
                  "max_independent_tokens_over_requested_budget": round(worst_ind, 3)}
        return r

    corpus_self = prepare_corpus("self", work)
    svc = make_services(work, "compliance-self-heur", tiktoken_mode="off")
    try:
        index_corpus(svc, corpus_self, "self")
        out["self_corpus_heuristic_counter"] = run(svc, "self", [t for t, _ in SELF_TASKS])
    finally:
        svc.close()
    if ind:
        svc = make_services(work, "compliance-self-tiktoken", tiktoken_mode="auto")
        try:
            index_corpus(svc, corpus_self, "self")
            out["self_corpus_tiktoken_counter"] = run(svc, "self", [t for t, _ in SELF_TASKS])
        finally:
            svc.close()
    corpus_std = prepare_corpus("stdlib", work)
    svc = make_services(work, "compliance-stdlib", tiktoken_mode="off")
    try:
        index_corpus(svc, corpus_std, "stdlib")
        out["stdlib_corpus_heuristic_counter"] = run(svc, "stdlib", [q for q, _ in STDLIB_QUERIES[10:20]])
        if ind:
            rows = svc.db.query("SELECT content FROM chunks WHERE project_id='stdlib'")
            ratios = []
            for r in random.Random(7).sample(rows, min(400, len(rows))):
                i = ind.count(r["content"])
                if i:
                    ratios.append(svc.tokens.count(r["content"]) / i)
            out["heuristic_vs_tiktoken_on_stdlib_chunks"] = {
                "chunks": len(ratios), "mean_ratio_heuristic_over_tiktoken": round(statistics.fmean(ratios), 3),
                "p5": round(pct(ratios, 5) or 0, 3), "p95": round(pct(ratios, 95) or 0, 3),
                "note": "ratio < 1 means the chars/4 heuristic UNDER-counts real tiktoken tokens (the risky direction)"}
    finally:
        svc.close()
    return out


async def _dedup_detection(svc: Services, pid: str) -> dict[str, Any]:
    rnd = random.Random(7)
    rows = [r["content"] for r in svc.db.query("SELECT content FROM chunks WHERE project_id=? AND length(content) BETWEEN 400 AND 2400", (pid,))]
    rnd.shuffle(rows)
    seen: set[str] = set()
    originals: list[str] = []
    for c in rows:
        key = " ".join(c.split())
        if key not in seen and re.search(r"(?<![\w.])\d+(?![\w.])", c):
            seen.add(key)
            originals.append(c)
        if len(originals) == 90:
            break

    def tweak_number(text: str) -> str:
        m = re.search(r"(?<![\w.])(\d+)(?![\w.])", text)
        return text[: m.start()] + str(int(m.group(1)) + 7) + text[m.end():] if m else text

    def swap_literal_case(text: str) -> str | None:
        m = re.search(r'"([^"\n]*[A-Za-z][^"\n]*)"', text)
        return text[: m.start(1)] + m.group(1).swapcase() + text[m.end(1):] if m else None

    exact = originals[:20]
    trailing = ["\n".join(line.rstrip() + "  " for line in c.splitlines()) + "\n\n" for c in originals[20:30]]
    comment = [c.rstrip() + "\n# reviewed\n" for c in originals[30:40]]
    changed = [tweak_number(c) for c in originals[40:60]]
    case = [v for v in (swap_literal_case(c) for c in originals[60:90]) if v is not None][:10]
    base = [{"id": f"o{i}", "text": t} for i, t in enumerate(originals)]
    base += [{"id": f"e{i}", "text": t} for i, t in enumerate(exact)]
    base += [{"id": f"t{i}", "text": t} for i, t in enumerate(trailing)]
    base += [{"id": f"m{i}", "text": t} for i, t in enumerate(comment)]
    base += [{"id": f"c{i}", "text": c} for i, c in enumerate(changed)]
    base += [{"id": f"s{i}", "text": c} for i, c in enumerate(case)]
    result: dict[str, Any] = {"items_sent": len(base)}
    async with Client(build_server(svc)) as c:
        for label, language in (("without_language", None), ("language_python", "python")):
            items = [{**it, "language": language} if language else it for it in base]
            r = await c.call_tool("context_deduplicate", {"project_id": pid, "items": items})
            if r.is_error:
                result[label] = {"error": str(r.content)[:300]}
                continue
            out = r.structured_content
            dropped = {d["id"]: d for d in out["duplicates"]}
            kept = {d["id"] for d in out["unique"]}

            def rate(prefix: str, n: int, want_dropped: bool) -> str:
                good = sum(f"{prefix}{i}" in (dropped if want_dropped else kept) for i in range(n))
                return f"{good}/{n}"

            result[label] = {
                "tokens_before": out["tokens_before"], "tokens_after": out["tokens_after"], "tokens_saved": out["tokens_saved"],
                "exact_copies_dropped": rate("e", len(exact), True),
                "trailing_space_blank_line_variants_dropped": rate("t", len(trailing), True),
                "appended_comment_variants_dropped": rate("m", len(comment), True),
                "one_number_changed_variants_kept": rate("c", len(changed), False),
                "string_literal_case_changed_variants_kept": rate("s", len(case), False),
                "distinct_originals_kept": rate("o", len(originals), False),
                "similar_but_different_flagged": len(out["similar_but_different"]),
                "drop_kinds_seen": sorted({d["kind"] for d in dropped.values()}),
            }
    result["note"] = ("originals are real stdlib chunks (shuffled, seed 7); a genuine repeat among them counts against "
                      "distinct_originals_kept. Appended comments are deliberately NOT treated as equivalent: equivalence "
                      "is only claimed when it is certain, so they are kept and flagged similar_but_different")
    return result


def bench_dedup(work: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    corpus = prepare_corpus("self", work)
    svc = make_services(work, "dedup-self")
    try:
        index_corpus(svc, corpus, "self")
        rows = []
        for a, b in DEDUP_PAIRS:
            ra = svc.assemble("self", AssembleRequest(task=a, profile="coding", budget=4000))
            plain = svc.assemble("self", AssembleRequest(task=b, profile="coding", budget=4000))
            withp = svc.assemble("self", AssembleRequest(task=b, profile="coding", budget=4000, previous_context_ids=[ra.package_id]))
            ids_a = {s.cand.item_id: RANK[s.rep] for s in ra.placed}
            ids_plain = {s.cand.item_id for s in plain.placed}
            ids_with = {s.cand.item_id: s for s in withp.placed}
            wasteful = sum(1 for i, s in ids_with.items() if i in ids_a and RANK[s.rep] <= ids_a[i] and s.status != "updated")
            upgraded = sum(1 for i, s in ids_with.items() if i in ids_a and RANK[s.rep] > ids_a[i])
            rows.append({"a_tokens": ra.budget["used"], "b_plain_tokens": plain.budget["used"], "b_with_previous_tokens": withp.budget["used"],
                         "tokens_avoided": withp.dedup["tokens_avoided"], "b_items_already_delivered": len(ids_plain & set(ids_a)),
                         "b_items_plain": len(ids_plain), "b_items_with_previous": len(ids_with),
                         "resent_at_same_or_lower_detail": wasteful, "resent_at_richer_detail": upgraded})
        m = statistics.fmean
        out["follow_up_package_with_previous_context"] = {
            "pairs": len(rows),
            "mean_b_tokens_without_previous": round(m(r["b_plain_tokens"] for r in rows)),
            "mean_b_tokens_with_previous": round(m(r["b_with_previous_tokens"] for r in rows)),
            "mean_tokens_avoided_estimate": round(m(r["tokens_avoided"] for r in rows)),
            "mean_items_of_b_already_delivered": round(m(r["b_items_already_delivered"] for r in rows), 1),
            "mean_items_in_plain_b": round(m(r["b_items_plain"] for r in rows), 1),
            "items_resent_at_same_or_lower_detail": sum(r["resent_at_same_or_lower_detail"] for r in rows),
            "items_resent_at_richer_detail": sum(r["resent_at_richer_detail"] for r in rows),
            "note": ("the assembler refills the freed budget with next-best items, so package size stays near the budget; the benefit is "
                     "that the follow-up carries NEW material instead of repeating what the subagent already has"),
            "rows": rows,
        }
    finally:
        svc.close()
    corpus = prepare_corpus("stdlib", work)
    svc = make_services(work, "dedup-stdlib")
    try:
        index_corpus(svc, corpus, "stdlib")
        out["context_deduplicate_detection"] = asyncio.run(_dedup_detection(svc, "stdlib"))
    finally:
        svc.close()
    return out


async def _memory_eval(svc: Services, pid: str) -> dict[str, Any]:
    qa = json.loads((ROOT / "benchmarks" / "memory_qa.json").read_text(encoding="utf-8"))
    docs: list[tuple[str, str]] = []
    for p in sorted(STDLIB.glob("*.py")):
        try:
            d = ast.get_docstring(ast.parse(p.read_text(encoding="utf-8", errors="replace")))
        except (SyntaxError, ValueError):
            continue
        if d and 200 <= len(d) <= 1500:
            docs.append((p.stem, " ".join(d.split())))
    docs = docs[:150]
    ids: dict[int, str] = {}
    async with Client(build_server(svc)) as c:
        for p, d in docs:
            await c.call_tool("memory_create", {"project_id": pid, "title": f"stdlib module {p}", "content": d, "kind": "research", "on_conflict": "ignore"})
        for i, e in enumerate(qa):
            r = await c.call_tool("memory_create", {"project_id": pid, "title": e["title"], "content": e["content"], "kind": e["kind"], "on_conflict": "ignore"})
            ids[i] = r.structured_content["memory"]["memory_id"]
        out: dict[str, Any] = {"memories": len(docs) + len(qa), "target_memories": len(qa), "distractor_memories": len(docs)}
        for mode in ("lexical", "semantic", "hybrid"):
            for qtype in ("kw", "para"):
                ranks: list[int | None] = []
                times: list[float] = []
                for i, e in enumerate(qa):
                    t0 = time.perf_counter()
                    r = await c.call_tool("memory_search", {"project_id": pid, "query": e[qtype], "mode": mode, "limit": 10})
                    times.append((time.perf_counter() - t0) * 1000.0)
                    got = [x["item_id"] for x in r.structured_content["results"]]
                    ranks.append(got.index(ids[i]) + 1 if ids[i] in got else None)
                n = len(qa)
                out[f"{mode}/{'keyword-overlap' if qtype == 'kw' else 'paraphrase'}"] = {
                    "recall@1": round(sum(x == 1 for x in ranks) / n, 3), "recall@3": round(sum(x is not None and x <= 3 for x in ranks) / n, 3),
                    "recall@10": round(sum(x is not None for x in ranks) / n, 3),
                    "mrr@10": round(sum(1 / x for x in ranks if x) / n, 3), "tool_latency": lat(times)}
    return out


def bench_memory(work: Path, local: bool = False, http_model: str | None = None) -> dict[str, Any]:
    embedding: dict[str, Any] = {}
    if http_model:
        embedding = {"provider": "openai-compatible", "model": http_model, "base_url": "http://127.0.0.1:11434/v1",
                     "timeout_s": 120.0, "batch_size": 64, **json.loads(os.environ.get("CG_BENCH_EMBED_EXTRA", "{}"))}
    if local:
        path = os.environ.get("CG_TEST_SENTENCE_MODEL")
        if not path or not Path(path).is_dir():
            raise ValueError("memory-local requires CG_TEST_SENTENCE_MODEL pointing to a local sentence-transformers model")
        embedding = {"provider": "sentence-transformers", "model": str(Path(path).resolve())}
    svc = make_services(work, "memory", embedding=embedding)
    try:
        if local and not (status := svc.embeddings.provider.check()).available:
            raise RuntimeError(status.reason)
        svc.projects.register(str(work), project_id="mem")
        return asyncio.run(_memory_eval(svc, "mem"))
    finally:
        svc.close()


def _same_json(text: str, structured: Any) -> bool:
    try:
        return json.loads(text) == structured
    except Exception:
        return False


def _host_view(result: Any) -> str:
    """What Copilot CLI 1.0.126-4 put in the model's context in a probe run (see "Agent-side cost"): the text blocks,
    then the compact structuredContent, except that one compact copy is sent when the single text block is the same
    JSON. Other hosts differ; this is the only one measured."""
    text = "".join(getattr(b, "text", "") for b in result.content)
    if result.structured_content is None:
        return text
    compact = json.dumps(result.structured_content, separators=(",", ":"), ensure_ascii=False)
    return compact if _same_json(text, result.structured_content) else f"{text}\n\n{compact}"


async def _agent_wire(work: Path, ind: TokenCounter | None) -> dict[str, Any]:
    from context_gateway.server import runtime

    corpus = prepare_corpus("self", work)
    counter = ind or TokenCounter(mode="off")
    out: dict[str, Any] = {"counter": counter.method}

    def tokens(s: str) -> int:
        return counter.count(s)

    def listing(tools: list[Any]) -> dict[str, int]:
        part = lambda key: tokens(json.dumps([getattr(t, key) for t in tools], separators=(",", ":")))  # noqa: E731
        return {"tools": len(tools), "total": tokens(json.dumps([t.model_dump(mode="json", exclude_none=True, by_alias=True) for t in tools], separators=(",", ":"))),
                "input_schemas": part("input_schema"), "output_schemas": part("output_schema"), "descriptions": part("description")}

    keep = runtime.strip_titles
    svc = make_services(work, "agentwire-listing")
    try:
        with_titles = None
        try:
            runtime.strip_titles = lambda node: node  # what a tools/list cost before schema titles were stripped
            async with Client(build_server(svc)) as c:
                with_titles = listing((await c.list_tools()).tools)
        finally:
            runtime.strip_titles = keep
        async with Client(build_server(svc)) as c:
            out["tools_list_tokens"] = {"titles_kept": with_titles, "titles_stripped": listing((await c.list_tools()).tools)}
    finally:
        svc.close()

    rows: dict[str, list[dict[str, int]]] = {"full": [], "lean": []}
    for detail in rows:
        svc = make_services(work, f"agentwire-{detail}", server={"response_detail": detail})
        try:
            index_corpus(svc, corpus, "w")
            async with Client(build_server(svc)) as c:
                for task, _expected in SELF_TASKS[:8]:
                    r = await c.call_tool("context_assemble", {"project_id": "w", "task": task, "token_budget": 3000, "strategy": "compact"})
                    full = r.structured_content if detail == "full" else None
                    rows[detail].append({"forwarded": tokens(_host_view(r)),
                                         "package": tokens(full["text"]) if full else 0})
        finally:
            svc.close()
    package = [row["package"] for row in rows["full"]]
    out["context_assemble_tokens_in_agent_context"] = {
        "tasks": len(package), "package_text_mean": round(statistics.mean(package)),
        "full_mean": round(statistics.mean(r["forwarded"] for r in rows["full"])),
        "lean_mean": round(statistics.mean(r["forwarded"] for r in rows["lean"])),
    }
    d = out["context_assemble_tokens_in_agent_context"]
    d["lean_vs_full"] = round(d["lean_mean"] / d["full_mean"], 3)
    return out


async def _wire(work: Path) -> dict[str, Any]:
    corpus = prepare_corpus("self", work)
    env = {**os.environ, "CG_TOKENS__TIKTOKEN_MODE": "off", "PYTHONUTF8": "1"}
    params = StdioServerParameters(command=sys.executable, args=["-m", "context_gateway", "serve"], cwd=corpus, env=env)
    out: dict[str, Any] = {"calls": {}}
    async with Client(params) as c:
        await c.call_tool("project_register", {"root_path": str(corpus), "project_id": "w"})
        calls = {
            "context_search(limit=5,stage=chunk)": ("context_search", {"project_id": "w", "query": "token budget assembly", "limit": 5, "stage": "chunk"}),
            "context_assemble(budget=3000)": ("context_assemble", {"project_id": "w", "task": "enforce the token budget when assembling a context package", "token_budget": 3000}),
            "project_get_state": ("project_get_state", {"project_id": "w"}),
            "token_estimate(small)": ("token_estimate", {"texts": ["hello world " * 20]}),
        }
        for label, (tool, args) in calls.items():
            r = await c.call_tool(tool, args)
            text_chars = sum(len(b.text) for b in r.content if getattr(b, "text", None))
            struct_chars = len(json.dumps(r.structured_content, separators=(",", ":"))) if r.structured_content is not None else 0
            out["calls"][label] = {"text_content_chars": text_chars, "structured_content_chars": struct_chars, "content_blocks": len(r.content),
                                   "text_block_is_json_copy_of_structured": bool(r.content) and _same_json(getattr(r.content[0], "text", ""), r.structured_content)}
            pkg = (r.structured_content or {}).get("text") if tool == "context_assemble" else None
            if pkg:
                out["calls"][label]["package_text_chars"] = len(pkg)
                out["calls"][label]["package_text_chars_json_escaped"] = len(json.dumps(pkg)) - 2
                out["calls"][label]["response_over_package_text"] = round(text_chars / len(pkg), 2)
        times: list[float] = []
        for _ in range(60):
            t0 = time.perf_counter()
            await c.call_tool("token_estimate", {"texts": ["x"]})
            times.append((time.perf_counter() - t0) * 1000.0)
        out["stdio_round_trip_token_estimate"] = lat(times)
        times = []
        for q in [q for q, _ in SELF_TASKS][:12] * 2:
            t0 = time.perf_counter()
            await c.call_tool("context_search", {"project_id": "w", "query": q, "limit": 5})
            times.append((time.perf_counter() - t0) * 1000.0)
        out["stdio_round_trip_context_search_first_sight"] = lat(times[:12])
        out["stdio_round_trip_context_search_repeat_cache_hit"] = lat(times[12:])
    return out


def bench_conflicts(work: Path) -> dict[str, Any]:
    """Precision/recall of memory conflict flags on the hand-labelled pairs in conflict_pairs.json (no services)."""
    from context_gateway.memory.conflicts import compare

    pairs = json.loads((ROOT / "benchmarks" / "conflict_pairs.json").read_text(encoding="utf-8"))["pairs"]
    cats: dict[str, dict[str, int]] = {}
    wrong: list[dict[str, Any]] = []
    m = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for p in pairs:
        signals = compare(*p["a"], *p["b"])[2]
        flagged = bool(signals)
        cat = cats.setdefault(p["cat"], {"pairs": 0, "flagged": 0})
        cat["pairs"] += 1
        cat["flagged"] += flagged
        m[("tp" if flagged else "fn") if p["conflict"] else ("fp" if flagged else "tn")] += 1
        if flagged != p["conflict"]:
            wrong.append({"id": p["id"], "expected": p["conflict"], "signals": [s["type"] for s in signals]})
    tp, fp, fn, tn = m["tp"], m["fp"], m["fn"], m["tn"]
    return {"pairs": len(pairs), **m, "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None,
            "false_positive_rate": round(fp / (fp + tn), 3) if fp + tn else None, "by_category": cats, "wrong": wrong}


BENCHES = {
    "indexing": lambda w, ind: bench_indexing(w),
    "latency": lambda w, ind: bench_latency(w),
    "packages": bench_packages,
    "compliance": bench_budget_compliance,
    "dedup": lambda w, ind: bench_dedup(w),
    "memory": lambda w, ind: bench_memory(w),
    "wire": lambda w, ind: asyncio.run(_wire(w)),
    "agent-wire": lambda w, ind: asyncio.run(_agent_wire(w, ind)),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    available = {**BENCHES, "latency-vec": lambda w, ind: bench_latency(w, "sqlite-vec"),
                 "conflicts": lambda w, ind: bench_conflicts(w),
                 "cold-cli": lambda w, ind: ops_timing.bench_cold_cli(w, ROOT),
                 "watcher": lambda w, ind: ops_timing.bench_watcher(w),
                 "refs": lambda w, ind: refs_eval.bench_refs(w, ROOT),
                 "lsp-warm": lambda w, ind: lsp_warm.bench_lsp_warm(w, ROOT),
                 "js-refs": lambda w, ind: jsrefs_eval.bench_js_refs(w),
                 "vector-index": lambda w, ind: vector_index_eval.bench_vector_index(
                     w, STDLIB_QUERIES, name="vecidx", embedding={"provider": "hashing"}),
                 "vector-index-big": lambda w, ind: vector_index_eval.bench_vector_index(
                     w, STDLIB_QUERIES, name="vecbig", embedding={"provider": "hashing"},
                     corpus=vector_index_eval.prepare_big_corpus(w), sizes=(10000, 20000, 40000)),
                 "vector-index-ollama-big": lambda w, ind: vector_index_eval.bench_vector_index(
                     w, STDLIB_QUERIES, name="vecollamabig", corpus=vector_index_eval.prepare_big_corpus(w), sizes=(10000,),
                     reuse=bool(os.environ.get("CG_BENCH_REUSE")),
                     embedding={"provider": "openai-compatible", "model": "all-minilm",
                                "base_url": "http://127.0.0.1:11434/v1", "timeout_s": 120.0, "batch_size": 64}),
                 "vector-index-ollama": lambda w, ind: vector_index_eval.bench_vector_index(
                     w, STDLIB_QUERIES, name=os.environ.get("CG_BENCH_VEC_NAME", "vecollama"), sizes=(2000, 5000),
                     reuse=bool(os.environ.get("CG_BENCH_REUSE")),
                     embedding={"provider": "openai-compatible", "model": os.environ.get("CG_BENCH_OLLAMA_MODEL", "all-minilm"),
                                "base_url": "http://127.0.0.1:11434/v1", "timeout_s": 120.0, "batch_size": 64}),
                 "packages-strict": lambda w, ind: bench_packages(w, ind, min_relevance=0.65),
                 "packages-compact": lambda w, ind: bench_packages(w, ind, strategy="compact"),
                 "packages-compact-sweep": lambda w, ind: bench_compact_sweep(w),
                 "packages-secondary": lambda w, ind: bench_secondary(w),
                 "memory-local": lambda w, ind: bench_memory(w, local=True),
                 "memory-http": lambda w, ind: bench_memory(w, http_model=os.environ.get("CG_BENCH_OLLAMA_MODEL", "all-minilm"))}
    ap.add_argument("--only", help="comma separated subset of: " + ",".join(available))
    ap.add_argument("--work-dir", default=str(ROOT / "logs" / "bench"))
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results" / "latest.json"))
    args = ap.parse_args()
    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    wanted = [s for s in (args.only.split(",") if args.only else BENCHES) if s]
    ind = independent_counter()
    out = Path(args.out)
    result: dict[str, Any] = {"machine": machine(), "independent_counter": ind.method if ind else None,
                              "gateway_counter": "chars/4 heuristic (tiktoken_mode=off) unless a section says otherwise",
                              "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    if out.exists() and args.only:
        try:
            result = {**json.loads(out.read_text(encoding="utf-8")), **result}
        except Exception:
            pass
    for name in wanted:
        t0 = time.perf_counter()
        print(f"== {name} ...", flush=True)
        result[name] = available[name](work, ind)
        result[name + "_bench_seconds"] = round(time.perf_counter() - t0, 1)
        print(json.dumps(result[name], indent=1)[:1800], flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
