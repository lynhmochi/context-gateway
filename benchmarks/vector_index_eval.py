"""Vector search benchmark: exact scans vs the optional IVF index, on vectors the gateway itself produced.

For each corpus size N (random subsets of one real corpus, so every size is real data) it reports exact latency
(pure-Python scan, and sqlite-vec when installed), the IVF build time, recall@10 against the exact top 10 (also the
cosine gap of the IVF answer), query latency with and without a metadata allowlist, and the in-memory index size.
The queries are the benchmark's hand-written code questions plus the first sentence of docstrings sampled from the
corpus. Registered in run_benchmarks.py as `vector-index` (hashing vectors), `vector-index-big` (hashing vectors on a
~40k chunk corpus) and `vector-index-ollama` (real neural vectors from a loopback Ollama server)."""

from __future__ import annotations

import ast
import json
import random
import shutil
import statistics as st
import sysconfig
import time
import tracemalloc
from pathlib import Path
from typing import Any

from context_gateway.config import Settings
from context_gateway.embeddings.ivf import IvfBackend
from context_gateway.embeddings.vectors import BruteForceBackend
from context_gateway.services import Services

STDLIB = Path(sysconfig.get_paths()["stdlib"])
IGNORE = ("test", "tests", "idlelib", "__pycache__", "turtledemo", "lib2to3", "ensurepip", "site-packages")
SKIP_FILES = ("*.pyc", "*.pyd", "*.dll", "*.exe", "*.pem", "*.zip")
TOP_K = 10


def _pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _lat(vals: list[float]) -> dict[str, float]:
    return {"mean_ms": round(st.fmean(vals), 2), "p50_ms": round(_pct(vals, 50), 2), "p95_ms": round(_pct(vals, 95), 2)}


def prepare_big_corpus(work: Path) -> Path:
    """The standard library plus the pure-Python packages installed next to it (all public, read from this machine)."""
    dest = work / "corpus-vecbig"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(STDLIB, dest / "stdlib", ignore=shutil.ignore_patterns(*IGNORE, *SKIP_FILES))
    site = Path(sysconfig.get_paths()["purelib"])
    shutil.copytree(site, dest / "site", ignore=shutil.ignore_patterns(
        "__pycache__", "*.pyc", "*.pyd", "*.dll", "*.exe", "*.so", "*.dist-info", "*.egg-info", "*.pth", "pip", "setuptools",
        "pkg_resources", "_distutils_hack", "test", "tests", "context_gateway", "*.js", "*.map", "*.json", "*.html"))
    return dest


def docstring_queries(corpus: Path, n: int, seed: int = 11) -> list[str]:
    """First sentence of function/class docstrings: short natural-language descriptions of real code."""
    rng = random.Random(seed)
    files = sorted(corpus.rglob("*.py"))
    rng.shuffle(files)
    out: list[str] = []
    for f in files:
        try:
            tree = ast.parse(f.read_text(encoding="utf-8", errors="replace"))
        except (SyntaxError, ValueError):
            continue
        docs = [d.split("\n\n")[0].replace("\n", " ").strip() for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and (d := ast.get_docstring(node))]
        docs = [" ".join(d.split()[:16]) for d in docs if 4 <= len(d.split()) <= 40]
        if docs:
            out.append(rng.choice(docs))
        if len(out) >= n:
            break
    return out


def _services(work: Path, name: str, embedding: dict[str, Any], keep: bool = False) -> Services:
    data = work / f"data-{name}"
    if data.exists() and not keep:
        shutil.rmtree(data)
    return Services(Settings.model_validate({"storage": {"data_dir": str(data)}, "tokens": {"tiktoken_mode": "off"},
                                             "embedding": embedding}), work)


def _subset(svc: Services, root: Path, src: str, dst: str, model_key: str, ids: list[int]) -> None:
    """A project `dst` holding the chunk vectors of `ids` only (vectors are all the vector backends read)."""
    if svc.db.scalar("SELECT 1 FROM projects WHERE id=?", (dst,)):  # a re-measured data dir keeps its subset projects
        svc.db.execute("DELETE FROM vectors WHERE project_id=?", (dst,))
    else:
        svc.projects.register(str(root), project_id=dst)
    rows = svc.db.query("SELECT owner_id, dim, vec, content_hash FROM vectors WHERE project_id=? AND owner_type='chunk' "
                        "AND model_key=?", (src, model_key))
    keep = set(ids)
    svc.db.executemany(
        "INSERT OR REPLACE INTO vectors (project_id, owner_type, owner_id, model_key, dim, vec, content_hash) "
        "VALUES (?, 'chunk', ?, ?, ?, ?, ?)",
        [(dst, r["owner_id"], model_key, r["dim"], r["vec"], r["content_hash"]) for r in rows if r["owner_id"] in keep])
    svc.db.execute("UPDATE projects SET data_version = data_version + 1 WHERE id=?", (dst,))


def _recall(truth: list[tuple[int, float]], got: list[tuple[int, float]]) -> tuple[float, float]:
    t = {i for i, _ in truth}
    hit = len(t & {i for i, _ in got}) / max(1, len(t))
    best = sum(s for _, s in truth)
    gap = (best - sum(s for _, s in got[: len(truth)])) / best if best > 0 else 0.0
    return hit, gap


def bench_vector_index(
    work: Path, labelled: list[tuple[str, list[str]]], *, name: str, embedding: dict[str, Any], corpus: Path | None = None,
    sizes: tuple[int, ...] = (2000, 5000, 10000, 20000), n_doc_queries: int = 150, reuse: bool = False,
) -> dict[str, Any]:
    """`labelled` are (query, path fragments of the answer); `reuse` re-measures an already embedded `data-<name>` (the
    vectors and the query vectors saved by an earlier run), so no embedding provider is needed (e.g. on another OS)."""
    data = work / f"data-{name}"
    saved = data / "queries.json"
    reuse = reuse and saved.exists() and (data / "gateway.db").exists()
    corpus = corpus or (work if reuse else _stdlib_copy(work))
    svc = _services(work, name, embedding, keep=reuse)
    out: dict[str, Any] = {"embedding": embedding, "reused_vectors": reuse}
    try:
        if not reuse:
            t0 = time.perf_counter()
            svc.projects.register(str(corpus), project_id="full")
            svc.index("full")
            out["index_wall_s"] = round(time.perf_counter() - t0, 1)
        model_key = svc.embeddings.model_key
        ids = [int(r["owner_id"]) for r in svc.db.query(
            "SELECT owner_id FROM vectors WHERE project_id='full' AND owner_type='chunk' AND model_key=?", (model_key,))]
        out.update(chunks_embedded=len(ids), model_key=model_key,
                   dim=svc.db.scalar("SELECT dim FROM vectors WHERE project_id='full' LIMIT 1"))
        if reuse:
            blob = json.loads(saved.read_text(encoding="utf-8"))
            texts, qvecs = blob["texts"], blob["vectors"]
        else:
            texts = [*(q for q, _ in labelled), *docstring_queries(corpus, n_doc_queries)]
            t0 = time.perf_counter()
            qvecs = [svc.embeddings.embed_query(t)[0] for t in texts]
            out["query_embed_each_ms"] = round((time.perf_counter() - t0) * 1000 / max(1, len(texts)), 2)
            saved.write_text(json.dumps({"texts": texts, "vectors": qvecs}), encoding="utf-8")
        keep = [i for i, v in enumerate(qvecs) if v]
        texts, qvecs = [texts[i] for i in keep], [qvecs[i] for i in keep]
        gold = {t: frags for t, frags in labelled if frags}
        paths = {int(r["id"]): r["path"] for r in svc.db.query(
            "SELECT c.id, s.path FROM chunks c JOIN sources s ON s.id = c.source_id WHERE c.project_id='full'")}
        out["queries"] = {"count": len(qvecs), "with_gold_path": sum(t in gold for t in texts)}

        def gold_hit(results: list[list[tuple[int, float]]]) -> float:
            hits = [any(f in paths.get(i, "") for i, _ in res for f in gold[t]) for t, res in zip(texts, results, strict=True) if t in gold]
            return round(sum(hits) / max(1, len(hits)), 3)

        sqlite_vec = None
        try:
            svc.db.load_sqlite_vec()
            from context_gateway.embeddings.vectors import SqliteVecBackend

            sqlite_vec = SqliteVecBackend()
        except Exception as exc:
            out["sqlite_vec"] = f"unavailable: {type(exc).__name__}"
        rng = random.Random(5)
        rows: list[dict[str, Any]] = []
        for n in [s for s in sizes if s < len(ids)] + [len(ids)]:
            pid = "full" if n == len(ids) else f"n{n}"
            if pid != "full":
                _subset(svc, corpus, "full", pid, model_key, rng.sample(ids, n))
            scope = svc.scope(pid)
            exact = BruteForceBackend()
            exact.search(scope, "chunk", model_key, qvecs[0], TOP_K)  # warm: the first call loads every vector
            t_exact, truth = [], []
            for q in qvecs:
                t = time.perf_counter()
                truth.append(exact.search(scope, "chunk", model_key, q, TOP_K))
                t_exact.append((time.perf_counter() - t) * 1000)
            row: dict[str, Any] = {"n": n, "exact_python": _lat(t_exact)}
            if sqlite_vec is not None:
                t_vec = []
                for q in qvecs[:60]:
                    t = time.perf_counter()
                    sqlite_vec.search(scope, "chunk", model_key, q, TOP_K)
                    t_vec.append((time.perf_counter() - t) * 1000)
                row["exact_sqlite_vec"] = _lat(t_vec)
            ivf = IvfBackend(min_vectors=1, duty=1.0)
            tracemalloc.start()
            base = tracemalloc.get_traced_memory()[0]
            t = time.perf_counter()
            ready = ivf.wait_ready(scope, "chunk", model_key, len(qvecs[0]))
            build_s = time.perf_counter() - t
            held = tracemalloc.get_traced_memory()[0] - base
            tracemalloc.stop()
            row["ivf_build_s"] = round(build_s, 1)
            if not ready:
                row["ivf_error"] = ivf.describe()
                rows.append(row)
                ivf.close()
                continue
            row["ivf_lists"] = ivf.describe()["indexes"][0]["lists"]
            row["ivf_index_bytes_per_vector"] = round(held / n)
            row["exact_cache_bytes_per_vector"] = _exact_bytes_per_vector(exact, scope, model_key, qvecs[0])
            sweep = {}
            row["gold_hit@10"] = {"exact": gold_hit(truth)}
            for frac in (0.05, 0.12, 0.25):
                ivf.nprobe = max(1, round(row["ivf_lists"] * frac))
                ivf.clear_cache()
                cold = []
                for q in qvecs:
                    t = time.perf_counter()
                    ivf.search(scope, "chunk", model_key, q, TOP_K)
                    cold.append((time.perf_counter() - t) * 1000)
                got, times = [], []
                for q in qvecs:
                    t = time.perf_counter()
                    got.append(ivf.search(scope, "chunk", model_key, q, TOP_K))
                    times.append((time.perf_counter() - t) * 1000)
                scored = [_recall(a, b) for a, b in zip(truth, got, strict=True)]
                label = f"nprobe={ivf.nprobe} ({int(frac * 100)}% of lists)"
                sweep[label] = {
                    "recall@10": round(st.fmean(r for r, _ in scored), 3),
                    "min_recall@10": round(min(r for r, _ in scored), 2),
                    "cosine_gap": round(st.fmean(g for _, g in scored), 4), **_lat(times),
                    "first_pass_mean_ms": round(st.fmean(cold), 2),
                    "cache_mb": round(ivf.describe()["vector_cache"]["bytes"] / 1048576, 1)}
                row["gold_hit@10"][label] = gold_hit(got)
            row["ivf"] = sweep
            ivf.nprobe = 0
            row["ivf_default"] = _filtered(ivf, exact, scope, model_key, qvecs, svc, pid)
            rows.append(row)
            ivf.close()
        out["by_size"] = rows
        return out
    finally:
        svc.close()


def _filtered(ivf: IvfBackend, exact: BruteForceBackend, scope: Any, model_key: str, qvecs: list[list[float]],
              svc: Services, pid: str) -> dict[str, Any]:
    """Default settings, with allowlists of different selectivity (a random subset standing in for a path filter)."""
    ids = [int(r["owner_id"]) for r in svc.db.query(
        "SELECT owner_id FROM vectors WHERE project_id=? AND owner_type='chunk' AND model_key=?", (pid, model_key))]
    rng = random.Random(3)
    res: dict[str, Any] = {}
    for label, frac in (("none", None), ("50%", 0.5), ("5%", 0.05), ("0.5%", 0.005)):
        allowed = None if frac is None else set(rng.sample(ids, max(1, int(len(ids) * frac))))
        scored, times = [], []
        for q in qvecs[:80]:
            truth = exact.search(scope, "chunk", model_key, q, TOP_K, allowed)
            t = time.perf_counter()
            got = ivf.search(scope, "chunk", model_key, q, TOP_K, allowed)
            times.append((time.perf_counter() - t) * 1000)
            scored.append(_recall(truth, got)[0])
        res[f"allowlist={label}"] = {"recall@10": round(st.fmean(scored), 3), **_lat(times)}
    return res


def _exact_bytes_per_vector(exact: BruteForceBackend, scope: Any, model_key: str, q: list[float]) -> int:
    exact.evict(scope.project_id, "chunk", model_key)
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    exact.search(scope, "chunk", model_key, q, TOP_K)
    held = tracemalloc.get_traced_memory()[0] - base
    tracemalloc.stop()
    n = exact.count(scope, "chunk", model_key)
    return round(held / max(1, n))


def _stdlib_copy(work: Path) -> Path:
    dest = work / "corpus-vecstdlib"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(STDLIB, dest, ignore=shutil.ignore_patterns(*IGNORE, *SKIP_FILES))
    return dest
