"""Watcher scheduling driven by an injected clock: coalescing, debounce, overflow and busy-retry without sleeping."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from context_gateway.errors import IndexBusy, StorageError
from context_gateway.indexing.watcher import _MAX_PENDING_PATHS, ProjectWatcher

DEBOUNCE = 0.5


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class FakeServices:
    def __init__(self, root: Path) -> None:
        self.projects = SimpleNamespace(root_of=lambda pid: root)
        self.settings = SimpleNamespace(indexing=SimpleNamespace(watch_debounce_s=DEBOUNCE))
        self.data_dir = root / ".context-gateway"
        self.calls: list[list[str] | None] = []
        self.failures: list[Exception] = []

    def index(self, project_id: str, paths: list[str] | None = None, **_: object) -> None:
        if self.failures:
            raise self.failures.pop(0)
        self.calls.append(paths)


@pytest.fixture
def rig(tmp_path: Path):
    clock, svc = Clock(), FakeServices(tmp_path)
    watcher = ProjectWatcher(svc, "p1", clock=clock)

    def touch(name: str, event: str = "modified", *, directory: bool = False, dest: str | None = None) -> None:
        watcher.handle(event, str(tmp_path / name), str(tmp_path / dest) if dest else None, directory)

    return SimpleNamespace(clock=clock, svc=svc, w=watcher, touch=touch, root=tmp_path)


def test_burst_is_coalesced_into_one_run_with_unique_sorted_paths(rig):
    for t, name in [(0.0, "b.py"), (0.1, "a.py"), (0.2, "b.py"), (0.2, "a.py")]:
        rig.clock.now = 100.0 + t
        rig.touch(name)
    rig.clock.now = 100.3
    assert rig.w.step() == pytest.approx(0.4) and rig.svc.calls == []  # still inside the quiet window
    rig.clock.now = 100.7
    assert rig.w.step() is None
    assert rig.svc.calls == [["a.py", "b.py"]] and rig.w.runs == 1
    assert rig.w.step() is None and len(rig.svc.calls) == 1  # nothing pending, nothing more to do


def test_debounce_is_trailing_edge_so_a_steady_stream_never_flushes_early(rig):
    for i in range(6):  # an event every 0.3 s, quieter than the window never happens
        rig.clock.now = 100.0 + 0.3 * i
        rig.touch(f"f{i}.py")
        assert rig.w.step() is not None
    assert rig.svc.calls == []
    rig.clock.now += DEBOUNCE
    assert rig.w.step() is None
    assert rig.svc.calls == [[f"f{i}.py" for i in range(6)]]


def test_wait_is_never_shorter_than_the_polling_floor(rig):
    rig.touch("a.py")
    rig.clock.now += DEBOUNCE - 0.001
    assert rig.w.step() == pytest.approx(0.02)


def test_more_than_the_path_limit_becomes_one_full_incremental_scan(rig):
    for i in range(_MAX_PENDING_PATHS + 1):
        rig.touch(f"gen/f{i}.py")
    rig.clock.now += DEBOUNCE
    rig.w.step()
    assert rig.svc.calls == [None]  # paths=None means the normal whole-project incremental run


def test_directory_events_force_a_full_scan_but_directory_mtime_changes_do_not(rig):
    rig.touch("pkg", "modified", directory=True)
    assert rig.w.step() is None and rig.svc.calls == []  # a directory's own mtime changes whenever a child does
    rig.touch("pkg", "created", directory=True)
    rig.clock.now += DEBOUNCE
    rig.w.step()
    assert rig.svc.calls == [None]


def test_moves_queue_both_ends_and_ignored_locations_queue_nothing(rig):
    rig.touch("old.py", "moved", dest="new.py")
    for ignored in (".git/index", ".context-gateway/gateway.db", "node_modules/x/index.js", "../outside.py"):
        rig.touch(ignored)
    rig.w.handle("opened", str(rig.root / "x.py"), None, False)  # unrelated event types
    rig.clock.now += DEBOUNCE
    rig.w.step()
    assert rig.svc.calls == [["new.py", "old.py"]]


def test_busy_index_requeues_the_same_work_and_restarts_the_quiet_window(rig):
    rig.touch("a.py")
    rig.svc.failures.append(IndexBusy("another run holds the lock"))
    rig.clock.now += DEBOUNCE
    rig.w.step()
    assert rig.svc.calls == [] and rig.w.runs == 0 and rig.w.errors == 0
    assert rig.w.step() == pytest.approx(DEBOUNCE)  # retried only after a fresh quiet window
    rig.touch("b.py")  # a change while waiting joins the retry
    rig.clock.now += DEBOUNCE
    rig.w.step()
    assert rig.svc.calls == [["a.py", "b.py"]] and rig.w.runs == 1


def test_busy_full_scan_stays_a_full_scan_on_retry(rig):
    rig.touch("pkg", "deleted", directory=True)
    rig.svc.failures.append(IndexBusy("busy"))
    rig.clock.now += DEBOUNCE
    rig.w.step()
    rig.clock.now += DEBOUNCE
    rig.w.step()
    assert rig.svc.calls == [None]


@pytest.mark.parametrize("failure", [StorageError("disk full"), RuntimeError("boom")])
def test_failed_runs_are_counted_and_not_retried_forever(rig, failure):
    rig.touch("a.py")
    rig.svc.failures.append(failure)
    rig.clock.now += DEBOUNCE
    rig.w.step()
    assert rig.w.errors == 1 and str(failure) in (rig.w.last_error or "")
    assert rig.w.step() is None  # dropped: the next change (or restart) triggers a fresh incremental run
    rig.touch("a.py")
    rig.clock.now += DEBOUNCE
    rig.w.step()
    assert rig.svc.calls == [["a.py"]] and rig.w.runs == 1


def test_real_events_reach_the_index_within_a_bounded_delay(tmp_path: Path):
    """watchdog's default 1 s emitter timeout made a single write take ~1.3 s on Windows at debounce 0.3 s; with the
    shorter observer timeout it is ~0.4 s. The bound is 3x the expected figure so a loaded machine does not flake."""
    import statistics
    import time

    from context_gateway.config import Settings
    from context_gateway.services import Services

    root = tmp_path / "repo"
    root.mkdir()
    (root / "seed.py").write_text("def seed():\n    return 1\n")
    svc = Services(Settings.model_validate({"storage": {"data_dir": str(tmp_path / "data")},
                                            "tokens": {"tiktoken_mode": "off"}}), root)
    try:
        svc.projects.register(str(root), project_id="w")
        svc.index("w")
        w = ProjectWatcher(svc, "w", debounce_s=0.3)
        w.start()
        try:
            time.sleep(0.5)
            delays = []
            for i, word in enumerate(["wqaaaa", "wqbbbb", "wqcccc"]):
                t0 = time.perf_counter()
                (root / f"{word}.py").write_text(f"def {word}():\n    return {i}\n")
                while time.perf_counter() - t0 < 10:
                    if any(c.path.endswith(f"{word}.py") for c in svc.search("w", f"def {word}", limit=5, mode="lexical").items):
                        break
                    time.sleep(0.02)
                delays.append(time.perf_counter() - t0)
                time.sleep(0.6)
            assert statistics.median(delays) < 1.2, delays
        finally:
            w.stop()
    finally:
        svc.close()
