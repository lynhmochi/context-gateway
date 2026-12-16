"""Optional file watcher (watchdog): keeps the index fresh while the server runs.

Events are debounced and turned into the same incremental, hash/mtime-checked index runs the CLI performs, so the
watcher adds no second code path: an excluded, ignored or sensitive file is filtered by the normal scanner rules."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..errors import GatewayError, IndexBusy
from ..log import get_logger
from .scanner import DEFAULT_EXCLUDE_DIRS

if TYPE_CHECKING:
    from ..services import Services

log = get_logger("watcher")
_ALWAYS_IGNORED = frozenset({".git", ".context-gateway"})
_MAX_PENDING_PATHS = 500  # beyond this a full incremental scan is cheaper than a long path list
# watchdog's default (1 s) is how long its Windows emitter holds events before delivering them: measured end-to-end
# 1.32 s per single write at debounce 0.3 s vs 0.43 s with 0.1 s, with no measurable idle CPU difference
_OBSERVER_TIMEOUT_S = 0.1


class ProjectWatcher:
    def __init__(self, svc: Services, project_id: str, debounce_s: float | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.svc = svc
        self.project_id = project_id
        self._clock = clock
        self.root = Path(svc.projects.root_of(project_id)).resolve()
        self.debounce_s = max(0.05, debounce_s if debounce_s is not None else svc.settings.indexing.watch_debounce_s)
        self._lock = threading.Lock()
        self._pending: set[str] = set()
        self._full = False
        self._last_event = 0.0
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._observer: Any = None
        self._thread: threading.Thread | None = None
        self.runs = 0
        self.errors = 0
        self.last_error: str | None = None
        try:
            self._data_rel = svc.data_dir.resolve().relative_to(self.root).parts[:1]
        except ValueError:
            self._data_rel = ()

    # ------------------------------------------------------------------ events
    def _rel(self, path: str) -> str | None:
        try:
            parts = Path(path).resolve().relative_to(self.root).parts
        except (ValueError, OSError):
            return None
        if not parts or parts[0] in _ALWAYS_IGNORED or tuple(parts[:1]) == self._data_rel:
            return None
        if any(p in DEFAULT_EXCLUDE_DIRS for p in parts[:-1]):
            return None
        return "/".join(parts)

    def handle(self, event_type: str, src: str, dest: str | None, is_directory: bool) -> None:
        if event_type not in ("created", "modified", "deleted", "moved"):
            return
        paths = [p for p in (self._rel(src), self._rel(dest) if dest else None) if p]
        if not paths:
            return
        with self._lock:
            if is_directory:
                if event_type != "modified":  # a directory's own mtime changes whenever a child does
                    self._full = True
            else:
                self._pending.update(paths)
            if len(self._pending) > _MAX_PENDING_PATHS:
                self._full = True
            self._last_event = self._clock()
        self._wake.set()

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer

        outer = self

        class _Handler(FileSystemEventHandler):
            def on_any_event(self, event: Any) -> None:
                outer.handle(event.event_type, str(event.src_path), str(getattr(event, "dest_path", "") or "") or None,
                             bool(event.is_directory))

        self._observer = Observer(timeout=_OBSERVER_TIMEOUT_S)
        self._observer.schedule(_Handler(), str(self.root), recursive=True)
        self._observer.start()
        self._thread = threading.Thread(target=self._loop, name=f"cg-watch-{self.project_id}", daemon=True)
        self._thread.start()
        log.info("watching project", extra={"project": self.project_id, "root": str(self.root)})

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._observer is not None:
            try:
                self._observer.stop()
                self._observer.join(timeout=3)
            except RuntimeError:
                pass
            self._observer = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=1.0)
            self._wake.clear()
            if self._stop.is_set():
                return
            wait = self.step()
            if wait is not None:
                self._stop.wait(wait)
                self._wake.set()

    def step(self) -> float | None:
        """One scheduling decision, kept free of sleeping so it can be driven by an injected clock.

        Flushes when the debounce window since the last event has elapsed. Returns the seconds still to wait when work
        is pending but too fresh, or None when nothing is pending (or the flush ran and set its own wake-up)."""
        with self._lock:
            if not (self._pending or self._full):
                return None
            wait = self.debounce_s - (self._clock() - self._last_event)
        if wait > 0:
            return max(0.02, wait)
        self.flush()
        return None

    def flush(self) -> bool:
        """Index what changed. Returns False when the work was put back (busy or failed) for a later retry."""
        with self._lock:
            paths, full = sorted(self._pending), self._full
            self._pending.clear()
            self._full = False
        if not paths and not full:
            return True
        try:
            self.svc.index(self.project_id, paths=None if full else paths)
            self.runs += 1
            return True
        except IndexBusy:
            retry = True
        except GatewayError as exc:
            retry, self.last_error = False, str(exc)
            self.errors += 1
            log.warning("watcher index failed: %s", exc)
        except Exception as exc:  # noqa: BLE001 - the watcher thread must never die
            retry, self.last_error = False, f"{type(exc).__name__}: {exc}"
            self.errors += 1
            log.warning("watcher index failed: %s", exc)
        if retry:
            with self._lock:
                self._pending.update(paths)
                self._full = self._full or full
                self._last_event = self._clock()
            self._wake.set()
        return False


class WatcherManager:
    """Owns one watcher per project when `indexing.watch` is on; a no-op otherwise."""

    def __init__(self, svc: Services):
        self.svc = svc
        self._watchers: dict[str, ProjectWatcher] = {}
        self._skipped: set[str] = set()
        self._lock = threading.Lock()  # two tool calls may ensure() the same project at once

    @property
    def enabled(self) -> bool:
        return bool(self.svc.settings.indexing.watch)

    def _root_missing(self, project_id: str) -> bool:
        """True only when the OS reports the root absent. Any other error (permissions, an offline volume such as
        ERROR_NOT_READY) is "cannot tell", so the watcher is still attempted as before."""
        try:
            os.stat(self.svc.projects.root_of(project_id))
        except (FileNotFoundError, NotADirectoryError):
            return True
        except (OSError, GatewayError):
            return False
        return False

    def ensure(self, project_id: str) -> bool:
        if not self.enabled or project_id in self._watchers:
            return project_id in self._watchers
        with self._lock:
            if project_id in self._watchers:
                return True
            # watchdog blocks about 2 s and then raises queue.Empty on a missing directory; one deleted worktree per
            # session made `serve --watch` miss the client's initialize timeout (31 stale projects took 61 s)
            if self._root_missing(project_id):
                if project_id not in self._skipped:
                    self._skipped.add(project_id)
                    log.info("not watching project %s: its root no longer exists", project_id)
                return False
            self._skipped.discard(project_id)
            try:
                w = ProjectWatcher(self.svc, project_id)
                w.start()
            except Exception as exc:  # noqa: BLE001 - a missing directory or watchdog problem must not break the server
                log.warning("cannot watch project %s: %s", project_id, exc)
                return False
            self._watchers[project_id] = w
            return True

    def start_all(self) -> int:
        if not self.enabled:
            return 0
        return sum(1 for p in self.svc.projects.list() if self.ensure(p["project_id"]))

    def stop_all(self) -> None:
        for w in self._watchers.values():
            w.stop()
        self._watchers.clear()

    def status(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "watching": {pid: {"runs": w.runs, "errors": w.errors, "last_error": w.last_error}
                                                       for pid, w in self._watchers.items()}}
