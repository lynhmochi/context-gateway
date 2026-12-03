"""Reference-finding benchmark: gateway lexical vs lexical + Python syntax, scored against Jedi on real code.

Ground truth is Jedi's `get_references` at every Python definition of the symbol (union over definitions, so a name
shared by several classes is not penalised for returning all of them: the gateway cannot choose between them without a
position). Jedi is an imperfect oracle: it misses uses through receivers it cannot infer, so *precision* here is a
lower bound on true precision while *recall* shows whether the syntax filter ever drops a line Jedi can prove is a
real reference. Scored at (path, line) granularity on a deterministic, hash-ordered sample of symbols.

Registered in run_benchmarks.py as the section `refs`."""

from __future__ import annotations

import hashlib
import re
import shutil
import statistics as st
import sys
import time
from pathlib import Path
from typing import Any

CODE_TYPES = {"definition", "import", "call", "reference"}


def _corpora(work: Path, root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    own = work / "refs_self"
    if not own.exists():
        own.mkdir(parents=True)
        for rel in ("src", "tests", "benchmarks"):
            shutil.copytree(root / rel, own / rel, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "results", "data"))
    out["self"] = own
    import importlib.util

    for pkg in ("_pytest", "mcp"):
        spec = importlib.util.find_spec(pkg)
        if spec and spec.submodule_search_locations:
            dest = work / f"refs_{pkg}"
            if not dest.exists():
                shutil.copytree(list(spec.submodule_search_locations)[0], dest / pkg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            out[pkg] = dest
    return out


def _services(work: Path, name: str):
    from context_gateway.config import Settings
    from context_gateway.services import Services

    data = work / f"refs_data_{name}"
    shutil.rmtree(data, ignore_errors=True)
    return Services(Settings.model_validate({"storage": {"data_dir": str(data)}, "tokens": {"tiktoken_mode": "off"}}), work)


def _def_position(root: Path, path: str, start: int, end: int, name: str, kind: str) -> tuple[int, int] | None:
    lines = (root / path).read_text(encoding="utf-8", errors="replace").split("\n")
    pat = re.compile(rf"\b(?:def|class)\s+({re.escape(name)})\b" if kind != "constant" else rf"^({re.escape(name)})\b")
    for ln in range(start, min(end, start + 12) + 1):
        m = pat.search(lines[ln - 1]) if ln <= len(lines) else None
        if m:
            return ln, m.start(1)
    return None


def _truth(root: Path, defs: list[tuple[str, int, int, str]], symbol: str, project) -> set[tuple[str, int]] | None:
    import jedi

    out: set[tuple[str, int]] = set()
    found = False
    for path, start, end, kind in defs[:6]:
        pos = _def_position(root, path, start, end, symbol, kind)
        if pos is None:
            continue
        found = True
        try:
            refs = jedi.Script(path=str(root / path), project=project).get_references(pos[0], pos[1], scope="project", include_builtins=False)
        except Exception:
            continue
        for r in refs:
            if r.module_path is None:
                continue
            try:
                rel = Path(r.module_path).resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                continue
            if r.line is not None:
                out.add((rel, r.line))
    return out if found else None


def _score(res: set, truth: set) -> tuple[float, float]:
    hit = len(res & truth)
    return (hit / len(res) if res else 1.0), (hit / len(truth) if truth else 1.0)


def _pct(xs: list[float]) -> float:
    return round(100 * st.mean(xs), 1) if xs else float("nan")


def aggregate(rs: list[dict[str, Any]]) -> dict[str, Any]:
    def micro(key_hit: str, key_n: str) -> float:
        n = sum(r[key_n] for r in rs)
        return round(100 * sum(r[key_hit] for r in rs) / n, 1) if n else float("nan")
    truth_total = sum(r["truth"] for r in rs)
    return {
        "symbols": len(rs),
        "precision_macro": {"old": _pct([r["old"][0] for r in rs]), "new_code": _pct([r["new_code"][0] for r in rs]), "new_all": _pct([r["new_all"][0] for r in rs])},
        "recall_macro": {"old": _pct([r["old"][1] for r in rs]), "new_code": _pct([r["new_code"][1] for r in rs]), "new_all": _pct([r["new_all"][1] for r in rs])},
        "precision_micro": {"old": micro("hit_old", "n_old"), "new_code": micro("hit_new_code", "n_new_code"), "new_all": micro("hit_new_all", "n_new_all")},
        "recall_micro": {k: round(100 * sum(r["hit_" + k] for r in rs) / truth_total, 1) if truth_total else float("nan") for k in ("old", "new_code", "new_all")},
        "lines_returned": {"old": sum(r["n_old"] for r in rs), "new_code": sum(r["n_new_code"] for r in rs), "new_all": sum(r["n_new_all"] for r in rs)},
        "true_lines_lost_by_filtering": sum(len(r["lost"]) for r in rs),
        # every oracle line is exactly one of: returned as a code line, returned but typed string/comment/doc,
        # dropped by the syntax filter (present with include_unrelated=True), or not produced even unfiltered
        "truth_lines": {
            "total": truth_total,
            "returned_as_code": sum(r["hit_new_code"] for r in rs),
            "returned_typed_as_text": sum(r["hit_new_all"] - r["hit_new_code"] for r in rs),
            "dropped_by_filter": sum(len(r["lost"]) for r in rs),
            "not_returned_even_unfiltered": sum(r["truth"] - r["hit_new_all"] - len(r["lost"]) for r in rs),
        },
    }


def bench_refs(work: Path, root: Path, per_corpus: int = 60) -> dict[str, Any]:
    import jedi

    sys.setrecursionlimit(max(sys.getrecursionlimit(), 5000))
    result: dict[str, Any] = {"jedi": jedi.__version__, "sample_per_corpus": per_corpus, "corpora": {}}
    rows_all: list[dict[str, Any]] = []
    for name, croot in _corpora(work, root).items():
        svc = _services(work, name)
        try:
            pid = name.strip("_")
            svc.projects.register(str(croot), project_id=pid)
            svc.index(pid)
            scope = svc.scope(pid)
            by_name: dict[str, list[tuple[str, int, int, str, bool]]] = {}
            for r in scope.query(
                "SELECT y.name, s.path, y.start_line, y.end_line, y.kind, y.parent FROM symbols y JOIN sources s ON "
                "s.id = y.source_id AND s.project_id = y.project_id WHERE y.project_id = :project_id AND s.language = 'python'"
            ):
                if not r["name"].startswith("__") and len(r["name"]) >= 4:
                    by_name.setdefault(r["name"], []).append((r["path"], r["start_line"], r["end_line"], r["kind"], bool(r["parent"])))
            names = sorted(by_name, key=lambda n: hashlib.sha1(n.encode()).hexdigest())
            import jedi as _j

            project = _j.Project(path=str(croot), smart_sys_path=False)
            rows: list[dict[str, Any]] = []
            t_old: list[float] = []
            t_new_cold: list[float] = []
            t_new_warm: list[float] = []
            skipped = {"few_matches": 0, "candidate_limit": 0, "no_truth": 0}
            for sym in names:
                if len(rows) >= per_corpus:
                    break
                defs = by_name[sym]
                t = time.perf_counter()
                old = svc.intel.find_references(scope, sym, limit=500)
                t_old.append(time.perf_counter() - t)
                if old["total"] < 3:
                    skipped["few_matches"] += 1
                    continue
                t = time.perf_counter()
                new = svc.intel.find_references(scope, sym, limit=500, root=croot)
                t_new_cold.append(time.perf_counter() - t)
                if "candidate limit" in new["note"]:
                    skipped["candidate_limit"] += 1
                    continue
                truth = _truth(croot, [d[:4] for d in defs], sym, project)
                if truth is None:
                    skipped["no_truth"] += 1
                    continue
                t = time.perf_counter()
                svc.intel.find_references(scope, sym, limit=500, root=croot)
                t_new_warm.append(time.perf_counter() - t)
                raw = svc.intel.find_references(scope, sym, limit=500, root=croot, include_unrelated=True)
                lines = lambda o, types=None: {(x["path"], x["line"]) for x in o["references"] if types is None or x["type"] in types}  # noqa: E731
                old_s, new_all, new_code, raw_all = lines(old), lines(new), lines(new, CODE_TYPES), lines(raw)
                dropped = raw_all - new_all
                rows.append({
                    "corpus": name, "symbol": sym, "defs": len(defs), "member": any(d[4] for d in defs), "truth": len(truth),
                    "old": _score(old_s, truth), "new_code": _score(new_code, truth), "new_all": _score(new_all, truth),
                    "n_old": len(old_s), "n_new_code": len(new_code), "n_new_all": len(new_all), "filtered": sum(new.get("filtered", {}).values()),
                    "lost": sorted(dropped & truth), "hit_old": len(old_s & truth), "hit_new_code": len(new_code & truth),
                    "hit_new_all": len(new_all & truth),
                })
        finally:
            svc.close()
        rows_all.extend(rows)
        result["corpora"][name] = {
            "symbols": len(rows), "skipped": skipped,
            "latency_ms": {"old_median": round(1000 * st.median(t_old), 1), "new_cold_median": round(1000 * st.median(t_new_cold), 1),
                           "new_warm_median": round(1000 * st.median(t_new_warm), 1) if t_new_warm else None},
        }

    result["overall"] = aggregate(rows_all)
    result["by_stratum"] = {
        "single_definition": aggregate([r for r in rows_all if r["defs"] == 1]),
        "name_shared_by_several_definitions": aggregate([r for r in rows_all if r["defs"] > 1]),
        "syntax_filter_changed_result": aggregate([r for r in rows_all if r["filtered"]]),
        "syntax_filter_no_effect": aggregate([r for r in rows_all if not r["filtered"]]),
    }
    result["lost_examples"] = [{"symbol": r["symbol"], "corpus": r["corpus"], "lines": r["lost"][:5]} for r in rows_all if r["lost"]][:15]
    return result
