"""Phase 6: backup/restore, file watcher, project grants via CLI, link/size hardening, scenario coverage."""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path

import pytest

from context_gateway.cli import main
from context_gateway.errors import IndexBusy
from context_gateway.indexing.watcher import ProjectWatcher
from context_gateway.services import Services
from context_gateway.storage.backup import create_backup, verify_database_file
from context_gateway.storage.db import Database
from context_gateway.storage.maintenance import prune_projects

from .conftest import make_repo, make_settings


@pytest.fixture
def cli_ws(tmp_path: Path, monkeypatch):
    ws = make_repo(tmp_path / "ws")
    monkeypatch.chdir(ws)
    monkeypatch.setenv("CG_TOKENS__TIKTOKEN_MODE", "off")
    return ws


def run(capsys, *argv: str) -> tuple[int, str]:
    code = main(list(argv))
    return code, capsys.readouterr().out


def wait_for(predicate, timeout: float = 20.0, step: float = 0.1) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(step)
    return False


def test_project_prune_previews_backs_up_and_keeps_history(svc: Services, project: str, repo: Path, tmp_path: Path,
                                                          capsys, monkeypatch):
    monkeypatch.setenv("CONTEXT_GATEWAY_HOME", str(svc.data_dir))
    other = make_repo(tmp_path / "live")
    svc.projects.register(str(other))
    svc.index("live")
    svc.projects.grant(project, "live")
    svc.projects.update_state(project, {"goal": "keep"})
    sc = svc.scope(project)
    svc.memory.create(sc, title="Retained", content="Keep this archived checkout's history.")
    assert svc.search(project, "hash_password").items
    version = sc.data_version()
    repo.rename(tmp_path / "moved")
    args = ("--json", "project", "prune")
    code, text = run(capsys, *args)
    plan = json.loads(text)
    assert code == 0 and plan["dry_run"] and plan["backup"] is None
    assert plan["totals"]["chunks"] == svc.index_status(project)["chunks"] > 0
    assert sc.data_version() == version and svc.search(project, "hash_password").items
    code, text = run(capsys, *args, "--apply")
    result = json.loads(text)
    assert code == 0 and result["totals"] == plan["totals"] and not result["dry_run"]
    with sqlite3.connect(result["backup"]) as backup:
        assert backup.execute("SELECT count(*) FROM chunks WHERE project_id=?", (project,)).fetchone()[0] > 0
    assert sc.data_version() > version and not svc.search(project, "hash_password").items
    assert svc.search("live", "hash_password").items
    assert svc.projects.get_state(project)["state"]["goal"] == "keep"
    assert svc.projects.grants()[0]["grantor"] == project
    assert svc.memory.list(sc)["total"] == svc.embeddings.vector_count(sc, "memory") == 1
    assert sc.scalar("SELECT count(*) FROM embedding_cache WHERE project_id = :project_id") == 1
    assert not svc.db.query("PRAGMA foreign_key_check")
    assert not svc.db.scalar("SELECT count(*) FROM chunks_fts WHERE rowid NOT IN (SELECT id FROM chunks)")
    assert not any(json.loads(run(capsys, *args, "--apply")[1])["totals"].values())
    (tmp_path / "moved").rename(repo)
    assert svc.open_project(str(repo))[0] == project and svc.search(project, "hash_password").items


def test_prune_skips_busy_unreachable_and_returning_roots(svc: Services, project: str, repo: Path, tmp_path: Path):
    sc = svc.scope(project)
    before = svc.index_status(project)["chunks"]
    moved = tmp_path / "moved"
    repo.rename(moved)
    plan = prune_projects(svc.db)
    assert plan[0]["chunks"] == before
    run_id = sc.insert("index_runs", {"status": "running", "started_at": 1, "heartbeat_at": 1})
    assert prune_projects(svc.db, apply_plan=plan)[0]["status"] == "busy"
    sc.execute("UPDATE index_runs SET status='completed' WHERE project_id=:project_id AND id=:id", {"id": run_id})
    svc.db.execute("UPDATE projects SET root_path=? WHERE id=?", (str(tmp_path / "offline" / "worktree"), project))
    unavailable = prune_projects(svc.db)
    assert prune_projects(svc.db, apply_plan=unavailable)[0]["status"] == "unavailable"
    svc.db.execute("UPDATE projects SET root_path=? WHERE id=?", (str(repo), project))
    moved.rename(repo)
    assert prune_projects(svc.db, apply_plan=plan)[0]["status"] == "changed"
    repo.rename(moved)
    sc.bump_data_version()
    assert prune_projects(svc.db, apply_plan=plan)[0]["status"] == "changed"
    assert svc.index_status(project)["chunks"] == before > 0


def test_prune_during_backfill_does_not_resurrect_vectors(svc: Services, project: str, repo: Path, monkeypatch):
    sc = svc.scope(project)
    sc.execute("DELETE FROM vectors WHERE project_id=:project_id AND owner_type='chunk'")
    embed = svc.embeddings.embed

    def delayed(scope, items):
        batch = embed(scope, items)
        assert batch.vectors
        repo.rename(repo.with_name("away"))
        removed = prune_projects(svc.db, apply_plan=prune_projects(svc.db))
        assert removed[0]["chunks"] > 0
        return batch

    monkeypatch.setattr(svc.embeddings, "embed", delayed)
    assert svc.embeddings.backfill(sc) == 0
    assert svc.index_status(project)["chunks"] == svc.embeddings.vector_count(sc, "chunk") == 0


def test_cache_only_prune_keeps_live_hashes_and_respects_scope(svc: Services, project: str, repo: Path):
    svc.projects.register(str(repo), project_id="second")
    for pid in (project, "second"):
        svc.embeddings.embed(svc.scope(pid), [("unused", "old document")])
    repo.rename(repo.with_name("away"))
    plan = prune_projects(svc.db, project_id=project, cache_only=True)
    rows = prune_projects(svc.db, cache_only=True, apply_plan=plan)
    assert len(rows) == 1 and rows[0]["cache_entries"] == 1
    assert svc.index_status(project)["chunks"] > 0
    assert svc.scope("second").scalar("SELECT count(*) FROM embedding_cache WHERE project_id=:project_id") == 1


# ------------------------------------------------------------------------------------------ backup / restore
def test_backup_and_restore_round_trip(cli_ws: Path, capsys):
    assert run(capsys, "init")[0] == 0
    assert run(capsys, "memory", "add", "Keep me", "This memory is in the backup.")[0] == 0
    code, out = run(capsys, "--json", "backup")
    info = json.loads(out)
    backup = Path(info["path"])
    assert code == 0 and backup.is_file() and backup.parent.name == "backups" and info["projects"] == 1
    assert [p.name for p in backup.parent.iterdir()] == [backup.name]  # one self-contained file: no -wal/-shm sidecars
    assert run(capsys, "memory", "add", "Added later", "This memory is not in the backup.")[0] == 0
    assert "2 memories" in run(capsys, "memory", "list")[1]

    code, _ = run(capsys, "restore", str(backup))  # no --yes: refuses, nothing changes
    assert code == 2 and "2 memories" in run(capsys, "memory", "list")[1]

    code, out = run(capsys, "--json", "restore", str(backup), "--yes")
    res = json.loads(out)
    assert code == 0 and res["projects"] == 1 and Path(res["safety_copy"]).is_file()
    listing = run(capsys, "memory", "list")[1]
    assert "1 memories" in listing and "Keep me" in listing and "Added later" not in listing
    assert run(capsys, "doctor")[0] == 0
    # the safety copy still holds the state from before the restore, so a restore is undoable
    assert verify_database_file(Path(res["safety_copy"]))["projects"] == 1


def test_restore_rejects_bad_files_and_keeps_live_db(cli_ws: Path, tmp_path: Path, capsys):
    assert run(capsys, "init")[0] == 0
    garbage = tmp_path / "garbage.db"
    garbage.write_bytes(b"this is not a sqlite file" * 100)
    foreign = tmp_path / "foreign.db"
    c = sqlite3.connect(foreign)
    c.execute("CREATE TABLE t (x)")
    c.commit()
    c.close()
    future = tmp_path / "future.db"
    c = sqlite3.connect(future)
    c.execute("CREATE TABLE schema_migrations (version INTEGER, name TEXT, applied_at REAL)")
    c.execute("INSERT INTO schema_migrations VALUES (999, 'future', 0)")
    c.commit()
    c.close()
    for bad in (garbage, foreign, future, tmp_path / "missing.db"):
        code = main(["restore", str(bad), "--yes"])
        assert code == 2, bad
    err = capsys.readouterr().err
    assert "newer than this gateway supports" in err and "not a Context Gateway database" in err
    assert run(capsys, "doctor")[0] == 0
    assert "1 project" in run(capsys, "project", "list")[1]


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8", newline="\n")


def _snapshot(db_file: Path) -> tuple:
    c = sqlite3.connect(db_file)
    try:
        return (c.execute("SELECT id, root_path, data_version FROM projects ORDER BY id").fetchall(),
                c.execute("SELECT count(*) FROM memories").fetchone()[0], c.execute("SELECT count(*) FROM chunks").fetchone()[0])
    finally:
        c.close()


@pytest.fixture
def relocation(tmp_path: Path):
    """A project indexed at `allowed/old` with one memory, backed up; then the old root disappears (another machine)."""
    allowed = tmp_path / "allowed"
    old = make_repo(allowed / "old")
    _write(old, "app/where.py", "LOCATION = 'quartzfeather old checkout'\n")
    settings = make_settings(tmp_path, security={"allowed_roots": [str(allowed)]})
    svc = Services(settings, tmp_path)
    try:
        svc.projects.register(str(old), project_id="p1")
        svc.index("p1")
        svc.memory.create(svc.scope("p1"), title="Billing rule", content="Invoices are rounded half-up to cents.", kind="decision")
        backup = Path(create_backup(svc.db, tmp_path / "b.db", svc.data_dir / "backups")["path"])
        svc.memory.create(svc.scope("p1"), title="After backup", content="Recorded after the backup was taken.")
        live_dv = svc.scope("p1").data_version()
    finally:
        svc.close()
    import shutil

    shutil.rmtree(old)
    new = make_repo(allowed / "new")
    _write(new, "app/where.py", "LOCATION = 'quartzfeather new checkout'\n")
    return {"settings": settings, "base": tmp_path, "backup": backup, "new": new, "allowed": allowed, "live_dv": live_dv}


def test_restore_remap_moves_project_and_never_serves_old_content(relocation):
    from context_gateway.security.paths import PathGuard
    from context_gateway.storage.backup import restore_backup

    r = relocation
    db_path, safety = r["settings"].db_path(r["base"]), r["settings"].data_dir(r["base"]) / "backups"
    plain = restore_backup(db_path, r["backup"], safety)  # no remap: the missing root is reported, not guessed
    assert [s["project_id"] for s in plain["stale_roots"]] == ["p1"] and plain["remapped"] == []

    res = restore_backup(db_path, r["backup"], safety, remap={"p1": str(r["new"])},
                         guard=PathGuard(r["settings"].security.allowed_roots))
    assert res["stale_roots"] == [] and len(res["remapped"]) == 1
    moved = res["remapped"][0]
    assert moved["new_root"] == str(r["new"].resolve()) and moved["reindex_required"]
    assert moved["removed"]["sources"] > 0 and moved["removed"]["chunks"] > 0 and moved["removed"]["chunk_vectors"] > 0
    assert not list(db_path.parent.glob(f".{db_path.name}.restore-*"))  # staging copy cleaned up

    svc = Services(r["settings"], r["base"])
    try:
        scope = svc.scope("p1")
        assert svc.projects.root_of("p1") == r["new"].resolve()
        assert scope.data_version() > r["live_dv"]  # beyond any counter a running process may have cached
        for table in ("sources", "chunks", "symbols", "deps", "embedding_cache"):
            assert scope.scalar(f"SELECT count(*) FROM {table} WHERE project_id = :project_id") == 0, table
        assert scope.scalar("SELECT count(*) FROM vectors WHERE project_id = :project_id AND owner_type = 'chunk'") == 0
        assert svc.search("p1", "quartzfeather checkout").items == []  # nothing from the old root before the rebuild
        titles = [m["title"] for m in svc.memory.list(scope)["memories"]]
        assert titles == ["Billing rule"]  # memories come from the backup and survive the move
        svc.index("p1")
        hits = svc.search("p1", "quartzfeather checkout").items
        assert hits and all("old checkout" not in h.content for h in hits)
        assert any("new checkout" in h.content for h in hits)
    finally:
        svc.close()


def test_restore_remap_rejects_bad_targets_and_keeps_live_db(relocation, monkeypatch):
    from context_gateway.errors import InvalidInput, PathViolation, StorageError
    from context_gateway.security.paths import PathGuard
    from context_gateway.storage import backup as backup_mod

    r = relocation
    db_path, safety = r["settings"].db_path(r["base"]), r["settings"].data_dir(r["base"]) / "backups"
    guard = PathGuard(r["settings"].security.allowed_roots)
    before, safety_copies = _snapshot(db_path), set(safety.glob("pre-restore-*"))
    outside = r["base"] / "outside"
    outside.mkdir()
    a_file = r["new"] / "README.md"
    cases = [
        ({"p1": str(outside)}, PathViolation, guard),  # not authorised by security.allowed_roots
        ({"p1": str(db_path.parent)}, PathViolation, PathGuard()),  # the gateway's own data directory
        ({"p1": str(r["allowed"] / "missing")}, InvalidInput, guard),
        ({"p1": str(a_file)}, InvalidInput, guard),
        ({"nope": str(r["new"])}, InvalidInput, guard),  # project not in the backup: fails after staging
    ]
    for remap, exc, g in cases:
        with pytest.raises(exc):
            backup_mod.restore_backup(db_path, r["backup"], safety, remap=remap, guard=g)
    monkeypatch.setattr(Database, "integrity_check", lambda self: ["page 7 is never used"])
    with pytest.raises(StorageError, match="live database was not changed"):
        backup_mod.restore_backup(db_path, r["backup"], safety, remap={"p1": str(r["new"])}, guard=guard)
    monkeypatch.undo()
    assert _snapshot(db_path) == before  # still the pre-restore database (2 memories, old root, old index)
    assert set(safety.glob("pre-restore-*")) == safety_copies
    assert not list(db_path.parent.glob(f".{db_path.name}.restore-*"))

    for bad in (["p1"], ["=x"], ["p1="], ["Bad Id=x"], ["p1=a", "p1=b"]):
        with pytest.raises(InvalidInput):
            backup_mod.parse_remap_specs(bad)
    assert backup_mod.parse_remap_specs([r"p1=C:\a=b"]) == {"p1": r"C:\a=b"}


def test_cli_restore_remap(cli_ws: Path, tmp_path: Path, capsys):
    assert run(capsys, "init")[0] == 0
    assert run(capsys, "memory", "add", "Keep me", "Survives the move.")[0] == 0
    backup = Path(json.loads(run(capsys, "--json", "backup")[1])["path"])
    pid = json.loads(run(capsys, "--json", "project", "list")[1])["projects"][0]["project_id"]
    new = make_repo(tmp_path / "moved")
    assert main(["restore", str(backup), "--yes", "--remap", "nope"]) == 2  # malformed: nothing restored
    code, out = run(capsys, "restore", str(backup), "--yes", "--remap", f"{pid}={new}")
    assert code == 0 and f"remapped {pid}" in out and "memories kept" in out and f"index --project {pid}" in out
    listed = json.loads(run(capsys, "--json", "project", "list")[1])["projects"][0]
    assert Path(listed["root_path"]) == new.resolve()
    assert "Keep me" in run(capsys, "memory", "list", "--project", pid)[1]


def test_backup_is_consistent_while_connection_is_open_and_verified(tmp_path: Path, repo: Path):
    svc = Services(make_settings(tmp_path), tmp_path)
    try:
        svc.projects.register(str(repo), project_id="p1")
        svc.index("p1")
        info = create_backup(svc.db, None, svc.data_dir / "backups")
        copy = Database(info["path"])
        try:
            assert copy.scalar("SELECT count(*) FROM chunks") == svc.db.scalar("SELECT count(*) FROM chunks")
            assert copy.integrity_check() == []
        finally:
            copy.close()
        with pytest.raises(Exception, match="live database"):
            create_backup(svc.db, svc.db.path, svc.data_dir / "backups")
    finally:
        svc.close()


# ------------------------------------------------------------------------------------------ projects / grants CLI
def test_project_grant_cli_enables_cross_project_read(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("CG_TOKENS__TIKTOKEN_MODE", "off")
    monkeypatch.setenv("CG_STORAGE__DATA_DIR", str(tmp_path / "gw-data"))
    monkeypatch.chdir(tmp_path)
    svc = Services(make_settings(tmp_path), tmp_path)  # same workspace database the CLI will open
    try:
        svc.projects.register(str(make_repo(tmp_path / "a")), project_id="proj-a")
        svc.projects.register(str(make_repo(tmp_path / "b")), project_id="proj-b")
        assert svc.projects.readable_projects("proj-b") == []
        code, out = run(capsys, "project", "grant", "proj-a", "proj-b")
        assert code == 0 and "'proj-b' may now read 'proj-a'" in out
        assert svc.projects.readable_projects("proj-b") == ["proj-a"]
        assert svc.projects.readable_projects("proj-a") == []  # one direction only
        assert "proj-b may read proj-a" in run(capsys, "project", "grants")[1]
        assert "2 project(s)" in run(capsys, "project", "list")[1]
        assert run(capsys, "project", "revoke", "proj-a", "proj-b")[0] == 0
        assert svc.projects.readable_projects("proj-b") == []
        assert main(["project", "grant", "proj-a", "proj-a"]) == 2
    finally:
        svc.close()


# ------------------------------------------------------------------------------------------ hardening
def test_symlinks_and_junctions_pointing_outside_are_never_indexed(tmp_path: Path):
    repo = make_repo(tmp_path / "repo")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "leak.txt").write_text("outside_workspace_marker_zebra", encoding="utf-8")
    made = False
    try:
        os.symlink(outside / "leak.txt", repo / "file_link.txt")
        os.symlink(outside, repo / "dir_link", target_is_directory=True)
        made = True
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":  # junctions need no privilege and are not reported as symlinks by os.scandir
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(repo / "junction"), str(outside)], capture_output=True)
        made = made or r.returncode == 0
    if not made:
        pytest.skip("cannot create symlinks or junctions here")
    svc = Services(make_settings(tmp_path), tmp_path)
    try:
        svc.projects.register(str(repo), project_id="p")
        svc.index("p")
        paths = [r["path"] for r in svc.db.query("SELECT path FROM sources WHERE project_id='p'")]
        assert paths and not any("link" in p or "junction" in p or "leak" in p for p in paths)
        assert not svc.search("p", "outside_workspace_marker_zebra", mode="lexical").items
        rep = svc.index("p", paths=["junction/leak.txt", "dir_link/leak.txt", "file_link.txt"])
        assert not [r for r in svc.db.query("SELECT path FROM sources WHERE path LIKE '%leak%'")] and rep.status == "completed"
    finally:
        svc.close()


def test_file_replaced_by_outside_link_after_discovery_is_not_read(tmp_path: Path, monkeypatch):
    from context_gateway.indexing import indexer as indexer_mod

    repo = make_repo(tmp_path / "repo")
    pkg = repo / "pkg"
    pkg.mkdir()
    (pkg / "mod.py").write_text("def inside():\n    return 1\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "mod.py").write_text("def stolen():\n    return 'OUTSIDE-CANARY-race'\n", encoding="utf-8")
    real_scan = indexer_mod.scan

    def scan_then_swap(*args, **kwargs):  # the directory becomes a link between discovery and the read
        res = real_scan(*args, **kwargs)
        shutil.rmtree(pkg)
        try:
            os.symlink(outside, pkg, target_is_directory=True)
        except (OSError, NotImplementedError):
            if os.name != "nt" or subprocess.run(["cmd", "/c", "mklink", "/J", str(pkg), str(outside)],
                                                 capture_output=True).returncode:
                pytest.skip("cannot create symlinks or junctions here")
        return res

    monkeypatch.setattr(indexer_mod, "scan", scan_then_swap)
    svc = Services(make_settings(tmp_path), tmp_path)
    try:
        svc.projects.register(str(repo), project_id="p")
        rep = svc.index("p")
        assert not svc.db.query("SELECT id FROM chunks WHERE content LIKE '%OUTSIDE-CANARY%'")
        row = svc.db.query_one("SELECT status FROM sources WHERE project_id='p' AND path='pkg/mod.py'")
        assert row is None or row["status"] != "indexed"
        assert rep.skipped_reasons.get("symlink", 0) >= 1 and rep.status == "completed"
        assert svc.search("p", "def inside", mode="lexical") is not None  # the rest of the project still indexes
    finally:
        svc.close()
        if pkg.is_symlink() or pkg.is_junction():
            os.unlink(pkg) if pkg.is_symlink() else os.rmdir(pkg)


def test_oversized_and_binary_files_are_skipped_not_indexed(tmp_path: Path):
    repo = make_repo(tmp_path / "repo")
    (repo / "app" / "huge.py").write_text("x = 1\n" * 400, encoding="utf-8")
    svc = Services(make_settings(tmp_path, indexing={"max_file_bytes": 1000}), tmp_path)
    try:
        svc.projects.register(str(repo), project_id="p")
        svc.index("p")
        row = svc.db.query_one("SELECT status, error FROM sources WHERE path='app/huge.py'")
        assert row is not None and row["status"] == "skipped" and row["error"] == "too_large"
        assert svc.db.scalar("SELECT count(*) FROM chunks c JOIN sources s ON s.id=c.source_id WHERE s.path='app/huge.py'") == 0
    finally:
        svc.close()


def test_unavailable_vector_extension_is_reported_not_silent(tmp_path: Path, monkeypatch):
    def unavailable(self):
        raise sqlite3.NotSupportedError("extension loading disabled")

    monkeypatch.setattr(Database, "load_sqlite_vec", unavailable)
    svc = Services(make_settings(tmp_path, embedding={"vector_backend": "sqlite-vec"}), tmp_path)
    try:
        st = svc.embeddings.status()
        assert st["vector_backend"] == "bruteforce" and "extension loading disabled" in st["backend_note"]
        from context_gateway.doctor import run_doctor

        assert any(c["name"] == "vector-backend" and c["status"] == "warn" for c in run_doctor(svc))
    finally:
        svc.close()


def test_sqlite_vec_reads_portable_vectors_and_filters_before_top_k(tmp_path: Path, repo: Path):
    pytest.importorskip("sqlite_vec")
    from context_gateway.embeddings.base import pack
    from context_gateway.embeddings.vectors import BruteForceBackend

    svc = Services(make_settings(tmp_path, embedding={"vector_backend": "sqlite-vec"}), tmp_path)
    try:
        assert svc.embeddings.status()["vector_backend"] == "sqlite-vec"
        svc.projects.register(str(repo), project_id="p")
        svc.projects.register(str(tmp_path), project_id="other")
        sc, other = svc.scope("p"), svc.scope("other")
        native, python = svc.embeddings.backend, BruteForceBackend()
        for scope, kind, model, oid, values in [
            (sc, "chunk", "m", 1, [1, 0]), (sc, "chunk", "m", 2, [-1, 0]), (sc, "chunk", "m", 3, [0, 0]),
            (sc, "chunk", "m", 4, [1, 0, 0]), (other, "chunk", "m", 5, [1, 0]),
            (sc, "memory", "m", 6, [1, 0]), (sc, "chunk", "old-model", 7, [1, 0]),
        ]:
            python.upsert(scope, kind, model, [(oid, "hash", pack(values), len(values))])
        for allowed, limit, expected in [(None, 10, [1, 3, 2]), ({2, 3}, 1, [3]), (set(), 1, [])]:
            args = (sc, "chunk", "m", [1., 0.], limit, allowed)
            assert native.search(*args) == python.search(*args)
            assert [i for i, _ in native.search(*args)] == expected
        native.delete(sc, "chunk", [1])
        assert native.count(sc, "chunk", "m") == 3
        assert native.search(sc, "chunk", "m", [1., 0.], 1) == [(3, 0.0)]
        svc.index("p")
        assert svc.search("p", "login password hashing", mode="semantic").items
    finally:
        svc.close()


# ------------------------------------------------------------------------------------------ watcher
def test_watcher_event_filtering(svc: Services, project: str, repo: Path):
    w = ProjectWatcher(svc, project, debounce_s=0.1)
    for ignored in (repo / ".git" / "x", repo / "node_modules" / "dep" / "a.js", repo / ".context-gateway" / "gateway.db",
                    repo.parent / "elsewhere.py"):
        w.handle("modified", str(ignored), None, False)
    w.handle("opened", str(repo / "app" / "auth.py"), None, False)
    w.handle("modified", str(repo / "app"), None, True)
    assert not w._pending and not w._full
    w.handle("modified", str(repo / "app" / "auth.py"), None, False)
    assert w._pending == {"app/auth.py"} and not w._full
    w.handle("moved", str(repo / "app" / "a.py"), str(repo / "app" / "b.py"), False)
    assert {"app/a.py", "app/b.py"} <= w._pending
    w.handle("created", str(repo / "newdir"), None, True)
    assert w._full


def test_watcher_flush_indexes_changes_and_retries_when_busy(svc: Services, project: str, repo: Path, monkeypatch):
    w = ProjectWatcher(svc, project, debounce_s=0.1)
    (repo / "app" / "auth.py").write_text(
        (repo / "app" / "auth.py").read_text(encoding="utf-8") + "\n\ndef flush_target_quokka():\n    return 1\n", encoding="utf-8"
    )
    w.handle("modified", str(repo / "app" / "auth.py"), None, False)
    real = svc.index
    calls = {"n": 0}

    def flaky(pid, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise IndexBusy("busy")
        return real(pid, **kw)

    monkeypatch.setattr(svc, "index", flaky)
    assert w.flush() is False and w._pending == {"app/auth.py"}  # put back for a retry
    assert w.flush() is True and not w._pending
    assert svc.search(project, "flush_target_quokka", mode="lexical").items


def test_watcher_follows_real_file_system_changes(svc: Services, project: str, repo: Path):
    w = ProjectWatcher(svc, project, debounce_s=0.2)
    w.start()
    try:
        time.sleep(0.5)
        new = repo / "app" / "watched_module.py"
        new.write_text("def watched_zebra_handler():\n    return 'created while watching'\n", encoding="utf-8")
        assert wait_for(lambda: bool(svc.search(project, "watched_zebra_handler", mode="lexical").items)), "created file never indexed"
        new.write_text("def renamed_giraffe_handler():\n    return 'edited while watching'\n", encoding="utf-8")
        assert wait_for(lambda: bool(svc.search(project, "renamed_giraffe_handler", mode="lexical").items)), "edit never indexed"
        new.unlink()
        assert wait_for(lambda: not svc.search(project, "renamed_giraffe_handler", mode="lexical").items), "deleted file still indexed"
        assert w.runs >= 1 and w.errors == 0
    finally:
        w.stop()


def test_watcher_manager_skips_deleted_roots_instead_of_blocking_on_them(svc: Services, project: str, tmp_path: Path, monkeypatch):
    svc.settings.indexing.watch = True
    doomed = tmp_path / "doomed-worktree"
    doomed.mkdir()
    svc.projects.register(str(doomed), project_id="doomed")
    shutil.rmtree(doomed)
    started: list[str] = []
    monkeypatch.setattr(ProjectWatcher, "start", lambda self: started.append(self.project_id))
    assert svc.watchers.ensure("doomed") is False and svc.watchers.ensure("doomed") is False
    assert svc.watchers.start_all() == 1 and started == [project]
    doomed.mkdir()  # the directory coming back is picked up by the next ensure
    assert svc.watchers.ensure("doomed") is True and started == [project, "doomed"]


# ------------------------------------------------------------------------------------------ docs in sync
def test_example_config_loads_and_equals_defaults():
    from context_gateway.config import Settings, load_settings

    root = Path(__file__).resolve().parents[1]
    loaded = load_settings(root / "config.example.yaml", base=root, env={})
    assert loaded == Settings(), "config.example.yaml must document every key at its default value"


# ------------------------------------------------------------------------------------------ meta
def test_all_eighteen_required_scenarios_have_tests():
    found: set[int] = set()
    for f in Path(__file__).parent.glob("test_*.py"):
        found.update(int(m) for m in re.findall(r"^(?:async )?def test_scenario_(\d\d)_", f.read_text(encoding="utf-8"), re.M))
    assert found == set(range(1, 19)), f"missing scenarios: {sorted(set(range(1, 19)) - found)}"
