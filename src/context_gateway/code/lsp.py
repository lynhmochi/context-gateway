"""Language-server integration for position-based (semantic) reference lookup.

`PylspAdapter` (opt-in via `code.lsp = "pylsp"`, extra `context-gateway[lsp]`) runs python-lsp-server/Jedi as a local
child process over stdio JSON-RPC. By default (`code.lsp_idle_s > 0`) one warm process is kept per project root and
reused across requests; it is replaced when the index changed, after it idled or lived too long, when it dies, and it is
closed with the services. With `lsp_idle_s = 0` every request starts and stops its own process. Trust boundary:
- the command is fixed by the gateway (`sys.executable -I -m context_gateway.code.pylsp_runner`); nothing from the
  repository, the tool input or the gateway config is executed;
- the runner registers only pylsp's built-in Jedi reference/definition providers and the client disables pylsp
  project configuration sources, so workspace plugins and settings are not loaded (see pylsp_runner.py);
- the process runs on this machine with stdio pipes only; project code is never sent to a network service;
- results are returned as raw locations; `CodeIntel` keeps only locations under the project root that are indexed
  files (so exclusion, .gitignore and sensitive-file rules still apply).
`NullLspAdapter` (the default) makes reference finding fall back to the lexical text search."""

from __future__ import annotations

import importlib.util
import itertools
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

from .pylsp_runner import DROPPED_ENV

_MAX_MESSAGE_BYTES = 32 * 1024 * 1024
_MAX_SESSIONS = 2  # warm servers kept at once (one per project root); the least recently used is closed first
_MAX_SESSION_AGE_S = 1800.0  # a warm server is replaced after this long regardless of use, bounding its memory growth


class LspError(RuntimeError):
    pass


@dataclass(frozen=True)
class LspLocation:
    path: str  # absolute filesystem path as reported by the server (not yet scope-checked)
    line: int  # 1-based
    column: int = 1  # 1-based LSP character offset (UTF-16 code units; see utf16_to_index)
    kind: str = "reference"


class LspAdapter(Protocol):
    name: str
    languages: frozenset[str]

    def available(self) -> bool: ...

    def unavailable_reason(self) -> str | None: ...

    def definitions(self, root: Path, path: Path, line: int, column: int) -> list[LspLocation]: ...

    def references(self, root: Path, path: Path, line: int, column: int) -> list[LspLocation]: ...

    def refresh(self, root: Path, epoch: str) -> None:
        """The index of `root` is now at `epoch`; discard any warm state built under another epoch."""

    def close(self) -> None: ...


class NullLspAdapter:
    name = "none"
    languages: frozenset[str] = frozenset()

    def available(self) -> bool:
        return False

    def unavailable_reason(self) -> str | None:
        return "no language server configured (code.lsp = \"off\")"

    def definitions(self, root: Path, path: Path, line: int, column: int) -> list[LspLocation]:
        return []

    def references(self, root: Path, path: Path, line: int, column: int) -> list[LspLocation]:
        return []

    def refresh(self, root: Path, epoch: str) -> None:
        return None

    def close(self) -> None:
        return None


def uri_to_path(uri: str) -> Path | None:
    parsed = urlparse(uri)
    if parsed.scheme != "file":
        return None
    raw = unquote(parsed.path)
    if parsed.netloc:
        raw = f"//{parsed.netloc}{raw}"
    return Path(url2pathname(raw)) if os.name == "nt" else Path(raw)


class _StdioJsonRpc:
    """Minimal LSP base-protocol client (Content-Length framing) over a child process's stdio."""

    def __init__(self, cmd: list[str], *, cwd: Path, env: dict[str, str]):
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(cwd), env=env,
            creationflags=flags,
        )
        self._ids = itertools.count(1)
        self._inbox: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._stderr: list[bytes] = []
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self) -> None:
        out = self.proc.stdout
        assert out is not None
        try:
            while True:
                length = None
                while True:
                    header = out.readline()
                    if not header:
                        return
                    header = header.strip()
                    if not header:
                        break
                    name, _, value = header.decode("ascii", "replace").partition(":")
                    if name.strip().lower() == "content-length":
                        length = int(value.strip())
                if length is None or length < 0 or length > _MAX_MESSAGE_BYTES:
                    return
                body = out.read(length)
                if len(body) < length:
                    return
                self._inbox.put(json.loads(body.decode("utf-8")))
        except (OSError, ValueError):
            return
        finally:
            self._inbox.put(None)

    def _read_stderr(self) -> None:
        err = self.proc.stderr
        assert err is not None
        try:
            for chunk in iter(lambda: err.read(4096), b""):
                self._stderr.append(chunk)
                del self._stderr[:-4]
        except OSError:
            pass

    def stderr_tail(self) -> str:
        return b"".join(self._stderr).decode("utf-8", "replace").strip()[-600:]

    def _send(self, msg: dict[str, Any]) -> None:
        body = json.dumps({"jsonrpc": "2.0", **msg}).encode("utf-8")
        stdin = self.proc.stdin
        assert stdin is not None
        try:
            stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
            stdin.flush()
        except OSError as exc:
            raise LspError(f"language server pipe closed: {exc}") from exc

    def notify(self, method: str, params: Any) -> None:
        self._send({"method": method, "params": params})

    def request(self, method: str, params: Any, deadline: float) -> Any:
        rid = next(self._ids)
        self._send({"id": rid, "method": method, "params": params})
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LspError(f"language server timed out on {method}")
            try:
                msg = self._inbox.get(timeout=remaining)
            except queue.Empty:
                continue
            if msg is None:
                tail = self.stderr_tail()
                raise LspError(f"language server exited during {method}" + (f": {tail}" if tail else ""))
            if "method" in msg and "id" in msg:
                self._answer_server_request(msg)
            elif msg.get("id") == rid:
                if msg.get("error"):
                    raise LspError(f"{method} failed: {msg['error'].get('message', msg['error'])}")
                return msg.get("result")

    def _answer_server_request(self, msg: dict[str, Any]) -> None:
        method = msg.get("method")
        if method == "workspace/configuration":
            items = (msg.get("params") or {}).get("items") or []
            self._send({"id": msg["id"], "result": [None] * len(items)})
        elif method in ("client/registerCapability", "client/unregisterCapability", "window/workDoneProgress/create"):
            self._send({"id": msg["id"], "result": None})
        else:
            self._send({"id": msg["id"], "error": {"code": -32601, "message": f"unsupported: {method}"}})

    def close(self, deadline: float) -> None:
        try:
            if self.proc.poll() is None:
                self.request("shutdown", None, min(deadline, time.monotonic() + 3))
                self.notify("exit", None)
                self.proc.wait(timeout=3)
        except (LspError, subprocess.TimeoutExpired):
            pass
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait(timeout=5)
            for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                try:
                    if stream:
                        stream.close()
                except OSError:
                    pass


_PYLSP_SETTINGS = {
    "pylsp": {
        "configurationSources": [],
        "plugins": {
            name: {"enabled": False}
            for name in (
                "autopep8", "flake8", "jedi_completion", "jedi_hover", "jedi_highlight", "jedi_rename",
                "jedi_signature_help", "jedi_symbols", "mccabe", "preload", "pycodestyle", "pydocstyle", "pyflakes",
                "pylint", "rope_autoimport", "rope_completion", "yapf", "folding",
            )
        },
    }
}


def index_to_utf16(line_text: str, index: int) -> int:
    """Python str index -> LSP character offset (UTF-16 code units, the protocol default)."""
    return len(line_text[: max(0, index)].encode("utf-16-le")) // 2


def utf16_to_index(line_text: str, units: int) -> int:
    """LSP character offset (UTF-16 code units) -> Python str index."""
    count = 0
    for i, ch in enumerate(line_text):
        if count >= units:
            return i
        count += 2 if ord(ch) > 0xFFFF else 1
    return len(line_text)


class _Session:
    """One warm language-server process for one project root; `lock` serialises requests on its pipe."""

    __slots__ = ("key", "rpc", "lock", "started", "last_used", "requests", "version", "retired")

    def __init__(self, key: str):
        self.key = key
        self.rpc: _StdioJsonRpc | None = None
        self.lock = threading.Lock()
        self.started = self.last_used = time.monotonic()
        self.requests = 0
        self.version = 0
        self.retired = False


class PylspAdapter:
    """python-lsp-server + Jedi, started by the gateway itself; Python only."""

    name = "pylsp"
    languages: frozenset[str] = frozenset({"python"})

    def __init__(self, *, work_dir: Path, timeout_s: float = 30.0, idle_s: float = 0.0):
        self.work_dir = work_dir
        self.timeout_s = timeout_s
        self.idle_s = idle_s
        self.stats = {"spawned": 0, "reused": 0, "restarted_after_failure": 0, "invalidated": 0, "expired": 0}
        self._sessions: OrderedDict[str, _Session] = OrderedDict()
        self._epochs: dict[str, str] = {}
        self._guard = threading.Lock()
        self._stop = threading.Event()
        self._reaper: threading.Thread | None = None
        self._closed = False

    def unavailable_reason(self) -> str | None:
        missing = [m for m in ("pylsp", "jedi") if importlib.util.find_spec(m) is None]
        if missing:
            return f"python-lsp-server is not installed ({', '.join(missing)} missing; pip install 'context-gateway[lsp]')"
        return None

    def available(self) -> bool:
        return self.unavailable_reason() is None

    def command(self) -> list[str]:
        return [sys.executable, "-I", "-m", "context_gateway.code.pylsp_runner", "--work-dir", str(self.work_dir)]

    def definitions(self, root: Path, path: Path, line: int, column: int) -> list[LspLocation]:
        return self._locations("textDocument/definition", root, path, line, column, kind="definition")

    def references(self, root: Path, path: Path, line: int, column: int) -> list[LspLocation]:
        return self._locations("textDocument/references", root, path, line, column, kind="reference")

    # -- warm sessions --------------------------------------------------------------------------------------------
    @staticmethod
    def _key(root: Path) -> str:
        return os.path.normcase(str(root.resolve()))

    def refresh(self, root: Path, epoch: str) -> None:
        key = self._key(root)
        with self._guard:
            if self._epochs.get(key) == epoch:
                return
            had = key in self._epochs
            self._epochs[key] = epoch
            sess = self._sessions.pop(key, None)
        if sess is not None and had:
            self.stats["invalidated"] += 1
        if sess is not None:
            self._retire(sess)

    def close(self) -> None:
        with self._guard:
            self._closed = True
            sessions = list(self._sessions.values())
            self._sessions.clear()
        self._stop.set()
        for sess in sessions:
            self._retire(sess)
        reaper = self._reaper
        if reaper is not None and reaper is not threading.current_thread():
            reaper.join(timeout=5)

    def _retire(self, sess: _Session) -> None:
        """Stop a session that is no longer in the table, waiting for a request in flight to finish."""
        sess.retired = True
        with sess.lock:
            rpc, sess.rpc = sess.rpc, None
            if rpc is not None:
                rpc.close(time.monotonic() + 5)

    def _acquire(self, root: Path) -> _Session:
        key = self._key(root)
        now = time.monotonic()
        doomed: list[_Session] = []
        with self._guard:
            if self._closed:
                raise LspError("language server adapter is closed")
            sess = self._sessions.get(key)
            if sess is not None and (now - sess.last_used > self.idle_s or now - sess.started > _MAX_SESSION_AGE_S):
                self._sessions.pop(key)
                doomed.append(sess)
                self.stats["expired"] += 1
                sess = None
            if sess is None:
                sess = self._sessions[key] = _Session(key)
            self._sessions.move_to_end(key)
            while len(self._sessions) > _MAX_SESSIONS:
                doomed.append(self._sessions.popitem(last=False)[1])
            if self._reaper is None:
                self._reaper = threading.Thread(target=self._reap_loop, name="pylsp-reaper", daemon=True)
                self._reaper.start()
        for old in doomed:
            self._retire(old)
        return sess

    def _reap_loop(self) -> None:
        interval = max(0.05, min(self.idle_s / 4, 10.0))
        while not self._stop.wait(interval):
            now = time.monotonic()
            with self._guard:
                stale = [s for s in self._sessions.values()
                         if now - s.last_used > self.idle_s or now - s.started > _MAX_SESSION_AGE_S]
                busy = {s.key for s in stale if s.lock.locked()}
                stale = [s for s in stale if s.key not in busy]
                for s in stale:
                    self._sessions.pop(s.key, None)
                    self.stats["expired"] += 1
            for s in stale:
                self._retire(s)

    def _start(self, sess: _Session, root: Path, deadline: float) -> _StdioJsonRpc:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if k not in DROPPED_ENV}
        rpc = _StdioJsonRpc(self.command(), cwd=self.work_dir, env=env)
        try:
            root_uri = root.resolve().as_uri()
            rpc.request("initialize", {
                "processId": os.getpid(), "rootUri": root_uri, "rootPath": str(root.resolve()),
                "workspaceFolders": [{"uri": root_uri, "name": root.name}],
                "capabilities": {"textDocument": {"references": {}, "definition": {}}},
                "initializationOptions": {},
            }, deadline)
            rpc.notify("initialized", {})
            rpc.notify("workspace/didChangeConfiguration", {"settings": _PYLSP_SETTINGS})
        except BaseException:
            rpc.close(deadline + 5)
            raise
        self.stats["spawned"] += 1
        sess.started = time.monotonic()
        return rpc

    @staticmethod
    def _query(rpc: _StdioJsonRpc, sess: _Session | None, method: str, path: Path, text: str, line: int, column: int,
               deadline: float) -> Any:
        uri = path.resolve().as_uri()
        version = 1
        if sess is not None:
            sess.version += 1
            version = sess.version
        rpc.notify("textDocument/didOpen", {"textDocument": {"uri": uri, "languageId": "python", "version": version, "text": text}})
        try:
            lines = text.splitlines()
            line_text = lines[line - 1] if 0 < line <= len(lines) else ""
            params: dict[str, Any] = {"textDocument": {"uri": uri},
                                      "position": {"line": line - 1, "character": index_to_utf16(line_text, column - 1)}}
            if method == "textDocument/references":
                params["context"] = {"includeDeclaration": True}
            return rpc.request(method, params, deadline)
        finally:
            if sess is not None:  # the document must not outlive the request: later requests read the disk again
                try:
                    rpc.notify("textDocument/didClose", {"textDocument": {"uri": uri}})
                except LspError:
                    pass

    def _call(self, method: str, root: Path, path: Path, text: str, line: int, column: int) -> Any:
        if self.idle_s <= 0:
            deadline = time.monotonic() + self.timeout_s
            rpc = self._start(_Session("once"), root, deadline)
            try:
                return self._query(rpc, None, method, path, text, line, column, deadline)
            finally:
                rpc.close(deadline + 5)
        for attempt in range(3):
            sess = self._acquire(root)
            with sess.lock:
                if sess.retired:
                    continue
                deadline = time.monotonic() + self.timeout_s
                reused = sess.rpc is not None and sess.rpc.proc.poll() is None
                try:
                    if not reused:
                        if sess.rpc is not None:
                            sess.rpc.close(deadline + 5)
                            sess.rpc = None
                        sess.rpc = self._start(sess, root, deadline)
                    result = self._query(sess.rpc, sess, method, path, text, line, column, deadline)
                except BaseException:
                    # a failed or timed-out server may hold half a conversation: never reuse it
                    rpc, sess.rpc = sess.rpc, None
                    if rpc is not None:
                        rpc.close(time.monotonic() + 5)
                    with self._guard:
                        if self._sessions.get(sess.key) is sess:
                            del self._sessions[sess.key]
                    sess.retired = True
                    if reused and attempt == 0:
                        self.stats["restarted_after_failure"] += 1
                        continue  # the warm server had died; try once more with a fresh one
                    raise
                sess.requests += 1
                sess.last_used = time.monotonic()
                if reused:
                    self.stats["reused"] += 1
                return result
        raise LspError("language server session was replaced repeatedly during the request")

    def _locations(self, method: str, root: Path, path: Path, line: int, column: int, *, kind: str) -> list[LspLocation]:
        reason = self.unavailable_reason()
        if reason:
            raise LspError(reason)
        text = path.read_text(encoding="utf-8", errors="replace")
        result = self._call(method, root, path, text, line, column)
        if isinstance(result, dict):
            result = [result]
        out: list[LspLocation] = []
        for loc in result or []:
            uri_val = loc.get("uri") or loc.get("targetUri")
            rng = loc.get("range") or loc.get("targetSelectionRange") or {}
            start = rng.get("start") or {}
            p = uri_to_path(uri_val) if uri_val else None
            if p is None:
                continue
            out.append(LspLocation(str(p), int(start.get("line", 0)) + 1, int(start.get("character", 0)) + 1, kind))
        return out


def make_lsp_adapter(mode: str, *, work_dir: Path, timeout_s: float, idle_s: float = 0.0) -> LspAdapter:
    if mode == "pylsp":
        return PylspAdapter(work_dir=work_dir, timeout_s=timeout_s, idle_s=idle_s)
    return NullLspAdapter()
