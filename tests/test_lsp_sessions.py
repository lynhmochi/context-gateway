from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

from context_gateway.code import lsp as lsp_mod
from context_gateway.code.lsp import LspError, PylspAdapter

SERVER = Path(__file__).with_name("fake_lsp_server.py")


class FakeServerAdapter(PylspAdapter):
    """The real session machinery and JSON-RPC client, talking to tests/fake_lsp_server.py instead of pylsp."""

    def unavailable_reason(self):
        return None

    def command(self):
        return [sys.executable, "-I", str(SERVER)]


@pytest.fixture
def log(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "server.log"
    monkeypatch.setenv("FAKE_LSP_LOG", str(path))
    return path


def _events(log: Path) -> list[list[str]]:
    return [ln.split() for ln in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


def _root(tmp_path: Path, name: str = "proj") -> Path:
    root = tmp_path / name
    root.mkdir()
    (root / "a.py").write_text("one\ntwo\nthree\n", encoding="utf-8")
    return root


def _adapter(tmp_path: Path, **kw) -> FakeServerAdapter:
    return FakeServerAdapter(work_dir=tmp_path / "work", timeout_s=20, **kw)


def _wait(cond, seconds: float = 8.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_warm_session_is_reused_and_sends_the_current_file_every_time(tmp_path, log):
    root = _root(tmp_path)
    ad = _adapter(tmp_path, idle_s=60)
    try:
        first = ad.references(root, root / "a.py", 1, 1)
        (root / "a.py").write_text("one\ntwo\nthree\nfour\nfive\n", encoding="utf-8")  # edited between requests
        second = ad.references(root, root / "a.py", 1, 1)
        (root / "a.py").write_text("x\n", encoding="utf-8")
        third = ad.references(root, root / "a.py", 1, 1)
    finally:
        ad.close()
    assert [first[0].line, second[0].line, third[0].line] == [3, 5, 1]
    ev = _events(log)
    assert len({e[0] for e in ev}) == 1 and ad.stats["spawned"] == 1 and ad.stats["reused"] == 2
    assert [e[1] for e in ev].count("initialize") == 1
    # every request is bracketed by didOpen/didClose so the server never keeps a stale copy of a document
    methods = [e[1] for e in ev if e[1] != "initialize"]
    ref = "textDocument/references"
    assert methods[:4] == ["textDocument/didOpen", ref, "textDocument/didClose", "textDocument/didOpen"]
    assert methods.count("textDocument/didOpen") == methods.count("textDocument/didClose") == 3
    versions = [int(e[2]) for e in ev if e[1] == "textDocument/didOpen"]
    assert versions == sorted(set(versions))  # strictly increasing document versions


def test_idle_zero_keeps_one_process_per_request(tmp_path, log):
    root = _root(tmp_path)
    ad = _adapter(tmp_path, idle_s=0)
    ad.references(root, root / "a.py", 1, 1)
    ad.references(root, root / "a.py", 1, 1)
    ev = _events(log)
    assert len({e[0] for e in ev}) == 2 and ad.stats["spawned"] == 2 and ad.stats["reused"] == 0
    assert not ad._sessions and ad._reaper is None
    assert [e[1] for e in ev].count("exit") == 2  # each process was shut down cleanly


def test_an_idle_session_is_closed_by_the_reaper_and_the_next_request_starts_a_new_one(tmp_path, log):
    root = _root(tmp_path)
    ad = _adapter(tmp_path, idle_s=0.4)
    try:
        ad.references(root, root / "a.py", 1, 1)
        proc = next(iter(ad._sessions.values())).rpc.proc
        assert _wait(lambda: not ad._sessions) and ad.stats["expired"] == 1
        assert _wait(lambda: proc.poll() is not None)
        ad.references(root, root / "a.py", 1, 1)
        assert ad.stats["spawned"] == 2 and len({e[0] for e in _events(log)}) == 2
    finally:
        ad.close()


def test_an_index_epoch_change_retires_the_warm_session(tmp_path, log):
    root = _root(tmp_path)
    ad = _adapter(tmp_path, idle_s=60)
    try:
        ad.refresh(root, "1")
        ad.references(root, root / "a.py", 1, 1)
        ad.refresh(root, "1")  # same epoch: still warm
        ad.references(root, root / "a.py", 1, 1)
        assert ad.stats["spawned"] == 1 and ad.stats["invalidated"] == 0
        ad.refresh(root, "2")
        assert not ad._sessions and ad.stats["invalidated"] == 1
        ad.references(root, root / "a.py", 1, 1)
        assert ad.stats["spawned"] == 2
    finally:
        ad.close()


def test_a_warm_server_that_dies_is_replaced_once(tmp_path, log, monkeypatch):
    monkeypatch.setenv("FAKE_LSP_DIE_AFTER", "2")
    root = _root(tmp_path)
    ad = _adapter(tmp_path, idle_s=60)
    try:
        ad.references(root, root / "a.py", 1, 1)
        out = ad.references(root, root / "a.py", 1, 1)  # the warm process exits mid-request; a fresh one answers
        assert out[0].line == 3
        assert ad.stats["restarted_after_failure"] == 1 and ad.stats["spawned"] == 2
        # a server that fails on a cold start is not retried in a loop
        monkeypatch.setenv("FAKE_LSP_DIE_AFTER", "1")
        ad.refresh(root, "other")
        with pytest.raises(LspError, match="exited"):
            ad.references(root, root / "a.py", 1, 1)
        assert not ad._sessions
    finally:
        ad.close()


def test_close_stops_every_process_and_refuses_new_requests(tmp_path, log):
    root = _root(tmp_path)
    ad = _adapter(tmp_path, idle_s=60)
    ad.references(root, root / "a.py", 1, 1)
    proc = next(iter(ad._sessions.values())).rpc.proc
    ad.close()
    assert proc.poll() is not None and not ad._sessions
    assert not any(t.name == "pylsp-reaper" and t.is_alive() for t in threading.enumerate())
    with pytest.raises(LspError, match="closed"):
        ad.references(root, root / "a.py", 1, 1)
    ad.close()  # idempotent


def test_at_most_max_sessions_stay_warm_and_the_least_recently_used_root_is_evicted(tmp_path, log, monkeypatch):
    monkeypatch.setattr(lsp_mod, "_MAX_SESSIONS", 2)
    roots = [_root(tmp_path, f"p{i}") for i in range(3)]
    ad = _adapter(tmp_path, idle_s=60)
    try:
        procs = []
        for r in roots:
            ad.references(r, r / "a.py", 1, 1)
            procs.append(next(s for s in ad._sessions.values() if s.key.endswith(r.name)).rpc.proc)
        assert len(ad._sessions) == 2 and procs[0].poll() is not None and procs[2].poll() is None
        ad.references(roots[0], roots[0] / "a.py", 1, 1)  # the evicted root simply gets a new session
        assert ad.stats["spawned"] == 4 and len(ad._sessions) == 2
    finally:
        ad.close()


def test_concurrent_requests_for_one_root_share_one_process_and_do_not_interleave(tmp_path, log):
    root = _root(tmp_path)
    ad = _adapter(tmp_path, idle_s=60)
    results: list[int] = []
    errors: list[BaseException] = []

    def work():
        try:
            for _ in range(3):
                results.append(ad.references(root, root / "a.py", 1, 1)[0].line)
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(4)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
    finally:
        ad.close()
    assert not errors and results == [3] * 12
    assert ad.stats["spawned"] == 1 and ad.stats["reused"] == 11
    methods = [e[1] for e in _events(log) if e[1].startswith("textDocument/")]
    assert methods == ["textDocument/didOpen", "textDocument/references", "textDocument/didClose"] * 12
