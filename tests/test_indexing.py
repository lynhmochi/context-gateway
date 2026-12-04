from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from context_gateway.errors import (
    IndexBusy,
    InvalidInput,
    PathViolation,
    ProjectExists,
    ProjectNotFound,
    ScopeViolation,
)
from context_gateway.services import Services
from context_gateway.storage.scope import ProjectScope

from .conftest import make_repo, make_settings


def paths(svc: Services, pid: str, status: str = "indexed") -> set[str]:
    sc = svc.scope(pid)
    return {r["path"] for r in sc.query("SELECT path FROM sources WHERE project_id = :project_id AND status = :s", {"s": status})}


def test_scenario_01_register_multiple_independent_projects(svc: Services, tmp_path: Path):
    a = make_repo(tmp_path / "a")
    b = tmp_path / "b"
    b.mkdir()
    (b / "only_b.py").write_text("def only_in_b():\n    return 'b'\n", encoding="utf-8")
    ia, ca = svc.projects.register(str(a), project_id="alpha")
    ib, cb = svc.projects.register(str(b), project_id="beta")
    assert ca and cb and ia["project_id"] == "alpha" and ib["project_id"] == "beta"
    assert [p["project_id"] for p in svc.projects.list()] == ["alpha", "beta"]
    svc.index("alpha")
    svc.index("beta")
    assert "only_b.py" in paths(svc, "beta") and "only_b.py" not in paths(svc, "alpha")
    assert "app/auth.py" in paths(svc, "alpha") and "app/auth.py" not in paths(svc, "beta")
    # idempotent re-register; id collision with another root is rejected
    _, created = svc.projects.register(str(a), project_id="alpha")
    assert created is False
    with pytest.raises(ProjectExists):
        svc.projects.register(str(b), project_id="alpha")
    with pytest.raises(ProjectNotFound):
        svc.scope("nope")


def test_register_validates_root(svc: Services, tmp_path: Path):
    with pytest.raises(InvalidInput):
        svc.projects.register(str(tmp_path / "does-not-exist"))
    with pytest.raises(InvalidInput):
        svc.projects.register(str(tmp_path), project_id="Bad Id!")


def test_scenario_02_index_a_repository(svc: Services, repo: Path):
    svc.projects.register(str(repo), project_id="p")
    rep = svc.index("p")
    assert rep.status == "completed" and not rep.errors
    got = paths(svc, "p")
    assert {"app/auth.py", "app/db.py", "app/billing.py", "web/ui.js", "web/util.js", "README.md", "tests/test_auth.py"} <= got
    # exclusions: gitignore, dependency dirs, venv, logs, sensitive files, binaries
    assert not any(p.startswith(("ignored_dir", "node_modules", ".venv")) for p in got)
    assert "debug.log" not in got and ".env" not in got and "assets/logo.png" not in got
    sc = svc.scope("p")
    syms = {r["qualified_name"] for r in sc.query("SELECT qualified_name FROM symbols WHERE project_id = :project_id")}
    assert {"SessionManager", "SessionManager.create_session", "hash_password", "login", "UserCard", "renderUserList"} <= syms
    assert sc.scalar("SELECT COUNT(*) FROM chunks WHERE project_id = :project_id") >= 7
    assert sc.scalar("SELECT COUNT(*) FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE project_id = :project_id)") == sc.scalar(
        "SELECT COUNT(*) FROM chunks WHERE project_id = :project_id"
    )
    # import graph resolved: billing imports auth, auth imports db
    dep = sc.query(
        "SELECT s.path AS src, t.path AS dst FROM deps d JOIN sources s ON s.id = d.source_id "
        "JOIN sources t ON t.id = d.target_source_id WHERE d.project_id = :project_id"
    )
    edges = {(r["src"], r["dst"]) for r in dep}
    assert ("app/billing.py", "app/auth.py") in edges and ("app/auth.py", "app/db.py") in edges
    assert ("web/ui.js", "web/util.js") in edges
    # secrets in indexed content are never stored: the .env is excluded and inline secrets are redacted
    assert all("sk-abcdefghijklmnopqrstuvwxyz" not in (r["content"] or "") for r in sc.query("SELECT content FROM chunks WHERE project_id = :project_id"))


def test_inline_secret_redacted_at_index_time(svc: Services, repo: Path):
    (repo / "app" / "config.py").write_text('API_KEY = "AKIAABCDEFGHIJKLMNOP"\nTIMEOUT = 5\n', encoding="utf-8")
    svc.projects.register(str(repo), project_id="p")
    svc.index("p")
    sc = svc.scope("p")
    row = sc.query_one("SELECT c.content, c.secret_count FROM chunks c JOIN sources s ON s.id = c.source_id WHERE c.project_id = :project_id AND s.path = 'app/config.py'")
    assert "AKIAABCDEFGHIJKLMNOP" not in row["content"] and "[REDACTED" in row["content"] and row["secret_count"] >= 1
    assert "TIMEOUT = 5" in row["content"]


def test_structural_extractor_only_receives_eligible_files(svc: Services, repo: Path, monkeypatch):
    from context_gateway.code import tree_symbols

    extract_tree = tree_symbols.extract_tree
    parsed = []

    def observe(dialect, text):
        parsed.append(text)
        return extract_tree(dialect, text)

    monkeypatch.setattr(tree_symbols, "extract_tree", observe)
    for path in ["ignored_dir/skip.tsx", "node_modules/dep/skip.js", "web/generated.ts", "web/ok.tsx"]:
        prefix = "// Code generated by test. DO NOT EDIT.\n" if "generated" in path else ""
        (repo / path).write_text(prefix + f"// {path}\nexport function render() {{}}\n", encoding="utf-8")
    svc.projects.register(str(repo), project_id="p")
    svc.index("p")
    assert any("web/ok.tsx" in text for text in parsed)
    assert not any("skip." in text or "web/generated.ts" in text for text in parsed)


def test_scenario_13_incremental_update(svc: Services, project: str, repo: Path):
    first = svc.scope(project).scalar("SELECT COUNT(*) FROM chunks WHERE project_id = :project_id")
    rep0 = svc.index(project)
    assert rep0.indexed == 0 and rep0.updated == 0 and rep0.unchanged > 0  # nothing changed -> nothing re-read
    v0 = svc.scope(project).data_version()
    (repo / "app" / "billing.py").write_text(
        (repo / "app" / "billing.py").read_text(encoding="utf-8") + "\n\ndef apply_discount(total, pct):\n    return total * (1 - pct)\n",
        encoding="utf-8",
    )
    (repo / "app" / "newmod.py").write_text("def brand_new_function():\n    return 42\n", encoding="utf-8")
    os.remove(repo / "web" / "util.js")
    rep = svc.index(project)
    assert (rep.indexed, rep.updated, rep.removed) == (1, 1, 1)
    sc = svc.scope(project)
    syms = {r["name"] for r in sc.query("SELECT name FROM symbols WHERE project_id = :project_id")}
    assert {"apply_discount", "brand_new_function"} <= syms and "formatDate" not in syms
    assert "web/util.js" not in paths(svc, project)
    assert sc.data_version() > v0
    # no orphaned FTS rows after update/removal
    assert svc.db.scalar("SELECT COUNT(*) FROM chunks_fts WHERE rowid NOT IN (SELECT id FROM chunks)") == 0
    # the unresolved import in ui.js no longer points at a deleted file
    dangling = sc.scalar("SELECT COUNT(*) FROM deps d JOIN sources s ON s.id=d.source_id WHERE d.project_id = :project_id AND s.path='web/ui.js' AND d.target_source_id IS NOT NULL")
    assert dangling == 0
    assert sc.scalar("SELECT COUNT(*) FROM chunks WHERE project_id = :project_id") != first


def test_touched_file_with_same_content_is_not_reindexed(svc: Services, project: str, repo: Path):
    p = repo / "app" / "db.py"
    p.write_bytes(p.read_bytes())  # new mtime, same bytes
    rep = svc.index(project)
    assert rep.touched == 1 and rep.updated == 0 and rep.indexed == 0


def test_byte_unchanged_apps_script_file_becomes_javascript_code_on_reindex(svc: Services, repo: Path, monkeypatch):
    from context_gateway.code import symbols

    (repo / "apps").mkdir()
    (repo / "apps" / "Code.gs").write_text(
        "const SHEET_NAME = 'Data';\n\nfunction onOpen() {\n  SpreadsheetApp.getUi().createMenu('Tools').addToUi();\n}\n\n"
        "function doGet(e) {\n  return HtmlService.createHtmlOutput(SHEET_NAME);\n}\n", encoding="utf-8")
    svc.projects.register(str(repo), project_id="p")
    sc, root = svc.scope("p"), svc.projects.root_of("p")

    def state():
        src = sc.query_one("SELECT id, language FROM sources WHERE project_id = :project_id AND path = 'apps/Code.gs'")
        kinds = {r["kind"] for r in sc.query("SELECT kind FROM chunks WHERE project_id = :project_id AND source_id = :s",
                                             {"s": src["id"]})}
        return src["language"], kinds

    monkeypatch.delitem(symbols.EXT_LANGUAGE, ".gs")  # index as a build without the mapping did
    svc.index("p")
    assert state() == (None, {"config"})
    assert all(r["path"] != "apps/Code.gs" for r in svc.intel.symbol_lookup(sc, root, "onOpen")["results"])
    monkeypatch.undo()
    rep = svc.index("p")
    assert rep.updated == 1 and state() == ("javascript", {"code"})
    top = svc.intel.symbol_lookup(sc, root, "onOpen", language="javascript")["results"][0]
    assert (top["path"], top["kind"], top["start_line"], top["match"]) == ("apps/Code.gs", "function", 3, "exact")
    assert svc.intel.symbol_lookup(sc, root, "doGet")["results"][0]["path"] == "apps/Code.gs"
    assert svc.index("p").updated == 0  # once the language matches, the unchanged-file shortcut applies again


@pytest.mark.parametrize("reason", ["generated_file", "too_large"])
def test_legacy_apps_script_file_that_becomes_skipped_is_not_reprocessed_every_run(tmp_path: Path, monkeypatch, reason):
    from context_gateway.code import symbols

    repo = make_repo(tmp_path / "repo")
    body = "// Code generated by clasp. DO NOT EDIT.\nfunction onOpen() {}\n" if reason == "generated_file" else "var x = 1;\n" * 200
    (repo / "Code.gs").write_text(body, encoding="utf-8")
    svc = Services(make_settings(tmp_path, indexing={"max_file_bytes": 1000}), tmp_path)
    try:
        svc.projects.register(str(repo), project_id="p")
        monkeypatch.delitem(symbols.EXT_LANGUAGE, ".gs")  # legacy row recorded without a language
        svc.index("p")
        monkeypatch.undo()
        assert svc.index("p").skipped_reasons.get(reason) == 1
        row = svc.db.query_one("SELECT status, error, language FROM sources WHERE path = 'Code.gs'")
        assert (row["status"], row["error"], row["language"]) == ("skipped", reason, "javascript")
        assert svc.index("p").skipped == 0
    finally:
        svc.close()


def test_same_size_rewrite_with_restored_mtime_is_detected(svc: Services, project: str, repo: Path):
    p = repo / "app" / "db.py"
    st, old = p.stat(), p.read_bytes()
    new = old.replace(b"sqlite3", b"sqlite9", 1)
    assert len(new) == len(old) and new != old
    p.write_bytes(new)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))  # size and mtime both look untouched
    sc = svc.scope(project)
    assert svc.reader.chunk_freshness(sc, repo, ["app/db.py"]) == {"app/db.py": "stale"}
    rep = svc.index(project)
    assert rep.updated == 1
    assert "sqlite9" in "".join(r["content"] for r in sc.query(
        "SELECT c.content FROM chunks c JOIN sources s ON s.id = c.source_id WHERE c.project_id = :project_id "
        "AND s.path = 'app/db.py'"))
    assert svc.reader.chunk_freshness(sc, repo, ["app/db.py"]) == {"app/db.py": "fresh"}


def test_scenario_15_corrupted_and_missing_source_files(svc: Services, repo: Path):
    (repo / "app" / "broken.py").write_text("def broken(:\n    pass\n  oops\n", encoding="utf-8")
    (repo / "app" / "garbage.py").write_bytes(bytes(range(128, 256)) * 40)
    (repo / "app" / "binary_with_nul.dat2").write_bytes(b"abc\x00def" * 50)
    (repo / "app" / "latin.py").write_bytes("def caf\xe9():\n    return 1\n".encode("latin-1"))
    (repo / "empty.py").write_text("", encoding="utf-8")
    (repo / "huge.txt").write_text("x" * 2_000_000, encoding="utf-8")
    svc.projects.register(str(repo), project_id="p")
    rep = svc.index("p")  # must not raise
    assert rep.status == "completed"
    got = paths(svc, "p")
    assert "app/broken.py" in got  # syntax error: still indexed (as text), parse error recorded
    sc = svc.scope("p")
    assert sc.scalar("SELECT error FROM sources WHERE project_id = :project_id AND path = 'app/broken.py'")
    assert "app/garbage.py" in paths(svc, "p", "error")
    assert "app/binary_with_nul.dat2" in paths(svc, "p", "skipped")
    assert "huge.txt" in paths(svc, "p", "skipped")
    assert any(e["path"] == "app/garbage.py" for e in rep.errors)
    assert "app/latin.py" in got
    # a source file disappearing between scans is handled and cleaned from the index
    os.remove(repo / "app" / "db.py")
    rep2 = svc.index("p")
    assert rep2.removed == 1 and "app/db.py" not in paths(svc, "p")
    assert rep2.status == "completed"


def test_file_deleted_mid_run_is_reported_not_fatal(svc: Services, repo: Path, monkeypatch):
    svc.projects.register(str(repo), project_id="p")
    orig = svc.indexer._index_file
    victim = repo / "app" / "db.py"

    def flaky(scope, entry, row, force, report):
        if entry.rel == "app/db.py" and victim.exists():
            victim.unlink()
        return orig(scope, entry, row, force, report)

    monkeypatch.setattr(svc.indexer, "_index_file", flaky)
    rep = svc.index("p")
    assert rep.status == "completed" and any(e["path"] == "app/db.py" for e in rep.errors)
    assert "app/db.py" in paths(svc, "p", "error")
    monkeypatch.undo()
    assert svc.index("p").removed == 1  # next run drops it


def test_scenario_18_recover_from_interrupted_indexing(svc: Services, repo: Path, tmp_path: Path):
    svc.projects.register(str(repo), project_id="p")
    env = {**os.environ, "CG_TEST_CRASH_AFTER_FILES": "3", "CG_STORAGE__DATA_DIR": str(tmp_path / "gw-data"),
           "CG_TOKENS__TIKTOKEN_MODE": "off", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run(
        [sys.executable, "-m", "context_gateway.cli", "--workspace", str(tmp_path), "index", "--project", "p"],
        env=env, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 137, proc.stderr[-500:]  # simulated hard crash mid-run
    status = svc.scope("p").query_one("SELECT status FROM index_runs WHERE project_id = :project_id ORDER BY id DESC LIMIT 1")["status"]
    assert status == "running"  # the crashed run never finalised
    partial = len(paths(svc, "p"))
    assert 0 < partial < 8  # per-file commits survived, the rest is missing
    rep = svc.index("p")
    assert rep.recovered_runs == 1 and rep.status == "completed" and not rep.errors
    assert {"app/auth.py", "app/billing.py", "web/ui.js", "README.md"} <= paths(svc, "p")
    statuses = [r["status"] for r in svc.scope("p").query("SELECT status FROM index_runs WHERE project_id = :project_id ORDER BY id")]
    assert statuses == ["interrupted", "completed"]
    assert svc.db.integrity_check() == []
    assert svc.db.scalar("SELECT COUNT(*) FROM chunks_fts WHERE rowid NOT IN (SELECT id FROM chunks)") == 0
    # state is identical to a clean full index
    sc = svc.scope("p")
    a = sc.scalar("SELECT COUNT(*) FROM chunks WHERE project_id = :project_id")
    svc.index("p", force=True)
    assert sc.scalar("SELECT COUNT(*) FROM chunks WHERE project_id = :project_id") == a


def test_concurrent_index_of_same_project_is_rejected(svc: Services, project: str):
    lock = svc.indexer._lock_for(project)
    assert lock.acquire(blocking=False)
    try:
        with pytest.raises(IndexBusy):
            svc.index(project)
    finally:
        lock.release()


def test_project_scope_enforcement(svc: Services, project: str):
    sc = svc.scope(project)
    with pytest.raises(ScopeViolation):
        sc.query("SELECT * FROM chunks")  # no :project_id placeholder
    with pytest.raises(ScopeViolation):
        sc.query("SELECT * FROM chunks WHERE project_id = :project_id", {"project_id": "other"})
    with pytest.raises(ScopeViolation):
        sc.insert("symbols", {"project_id": "other", "source_id": 1, "name": "x", "qualified_name": "x", "kind": "function", "start_line": 1, "end_line": 1})
    other = ProjectScope(svc.db, "does-not-exist")
    assert other.scalar("SELECT COUNT(*) FROM chunks WHERE project_id = :project_id") == 0


def test_path_guard_blocks_traversal(svc: Services, repo: Path, tmp_path: Path):
    guard = svc.guard
    root = repo.resolve()
    assert guard.resolve_in_project(root, "app/auth.py") == root / "app" / "auth.py"
    for bad in ("../outside.txt", "app/../../outside.txt", str(tmp_path / "outside.txt")):
        with pytest.raises(PathViolation):
            guard.resolve_in_project(root, bad)
    with pytest.raises(InvalidInput):
        guard.resolve_in_project(root, "a\x00b")
    with pytest.raises(PathViolation):
        guard.normalize_rel("../x")


def test_allowed_roots_enforced(tmp_path: Path, repo: Path):
    from .conftest import make_settings

    allowed = tmp_path / "allowed"
    allowed.mkdir()
    s = Services(make_settings(tmp_path, security={"allowed_roots": [str(allowed)]}), tmp_path)
    try:
        with pytest.raises(PathViolation):
            s.projects.register(str(repo))
    finally:
        s.close()


def test_migrations_idempotent_and_versioned(tmp_path: Path):
    from context_gateway.storage.migrations import current_version, latest_version, migrate
    from .conftest import make_settings

    s = Services(make_settings(tmp_path), tmp_path)
    try:
        assert current_version(s.db) == latest_version()
        assert migrate(s.db) == []
    finally:
        s.close()
    s2 = Services(make_settings(tmp_path), tmp_path)  # reopen: nothing to apply
    try:
        assert s2.applied_migrations == []
    finally:
        s2.close()
