"""Reads source text for retrieval stages 3-4: path-guarded, only for indexed (hence non-ignored, non-sensitive)
files, secrets redacted, freshness checked against the content hash recorded at index time."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import Settings
from ..errors import GatewayError, InvalidInput, NotFound
from ..security.paths import PathGuard
from ..security.secrets import SecretScanner
from ..storage.scope import ProjectScope
from ..tokens.counter import TokenCounter
from ..util import sha256_bytes, sha256_text


@dataclass
class SourceSlice:
    path: str
    start_line: int
    end_line: int
    total_lines: int
    content: str
    token_count: int
    freshness: str  # fresh | stale | missing
    served_from: str  # disk | index
    truncated: bool = False
    redacted: int = 0
    content_hash: str = ""  # sha256 of the whole source file the slice was cut from (live bytes when served from disk)
    index_hash: str = ""  # sha256 of the file as recorded at index time
    notes: list[str] = field(default_factory=list)


def decode_bytes(data: bytes) -> str:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    return text[1:] if text.startswith("\ufeff") else text


class SourceReader:
    def __init__(self, settings: Settings, tokens: TokenCounter, secrets: SecretScanner, guard: PathGuard):
        self.settings = settings
        self.tokens = tokens
        self.secrets = secrets
        self.guard = guard

    def source_row(self, scope: ProjectScope, root: Path, path: str):
        rel = self.guard.relative_posix(root, self.guard.resolve_in_project(root, path))
        row = scope.query_one(
            "SELECT id, path, language, content_hash, mtime_ns, size, line_count, status FROM sources "
            "WHERE project_id = :project_id AND path = :p",
            {"p": rel},
        )
        if row is None or row["status"] != "indexed":
            raise NotFound(
                f"{rel!r} is not an indexed source of this project",
                hint="only indexed files are served (ignored, sensitive, binary and oversized files are excluded); "
                "run project_register / index to refresh",
            )
        return row

    def freshness(self, root: Path, row) -> tuple[str, bytes | None]:
        """Return (fresh|stale|missing, the current file bytes). Always compares content hashes: equal mtime and size do
        not prove equal bytes (a same-size edit with a restored mtime would otherwise look fresh)."""
        abs_path = self.guard.resolve_in_project(root, row["path"])
        try:
            data = abs_path.read_bytes()
        except OSError:
            return "missing", None
        return ("fresh" if sha256_bytes(data) == row["content_hash"] else "stale"), data

    def _finish(self, text: str, max_tokens: int | None) -> tuple[str, int, bool, int]:
        redacted = 0
        if self.settings.security.redact_secrets:
            red = self.secrets.redact(text)
            text, redacted = red.text, red.count
        truncated = False
        if max_tokens is not None:
            text, truncated = self.tokens.truncate(text, max_tokens)
        return text, self.tokens.count(text), truncated, redacted

    def read_lines(
        self,
        scope: ProjectScope,
        root: Path,
        path: str,
        start: int | None = None,
        end: int | None = None,
        max_tokens: int | None = None,
    ) -> SourceSlice:
        row = self.source_row(scope, root, path)
        state, data = self.freshness(root, row)
        total = int(row["line_count"])
        s = max(1, start or 1)
        e = end if end is not None else (s + 199 if start is not None else total)
        if e < s:
            raise InvalidInput("end_line must be >= start_line")
        notes: list[str] = []
        source_hash = row["content_hash"]
        if state == "missing":
            rows = scope.query(
                "SELECT c.content, c.start_line, c.end_line FROM chunks c WHERE c.project_id = :project_id "
                "AND c.source_id = :sid AND c.end_line >= :s AND c.start_line <= :e ORDER BY c.ordinal",
                {"sid": row["id"], "s": s, "e": e},
            )
            text = "\n".join(r["content"] for r in rows)
            if rows:
                s, e = int(rows[0]["start_line"]), int(rows[-1]["end_line"])
            notes.append("source file is missing on disk; served the indexed copy (may be outdated)")
            served = "index"
        else:
            assert data is not None
            source_hash = sha256_bytes(data)
            lines = decode_bytes(data).split("\n")
            total = len(lines)
            if start is None and end is None:
                e = total  # whole file: the live line count, not the (possibly older) indexed one
            s = min(s, total)
            e = min(e, total)
            text = "\n".join(lines[s - 1 : e])
            served = "disk"
            if state == "stale":
                notes.append("file changed since it was indexed; served live content from disk (re-index to refresh)")
        text, tok, truncated, redacted = self._finish(text, max_tokens)
        if truncated:
            notes.append(f"truncated to ~{max_tokens} tokens")
        return SourceSlice(
            path=row["path"], start_line=s, end_line=e, total_lines=total, content=text, token_count=tok,
            freshness=state, served_from=served, truncated=truncated, redacted=redacted,
            content_hash=source_hash, index_hash=row["content_hash"], notes=notes,
        )

    def read_full(self, scope: ProjectScope, root: Path, path: str, max_tokens: int) -> SourceSlice:
        return self.read_lines(scope, root, path, None, None, max_tokens=max_tokens)

    def chunk_freshness(self, scope: ProjectScope, root: Path, paths: list[str]) -> dict[str, str]:
        """Per-file staleness for a set of indexed paths (reads and hashes each file once)."""
        out: dict[str, str] = {}
        for p in dict.fromkeys(paths):
            rows = scope.query(
                "SELECT path, content_hash, mtime_ns, size FROM sources WHERE project_id = :project_id AND path = :p", {"p": p}
            )
            if not rows:
                out[p] = "missing"
                continue
            try:
                out[p] = self.freshness(root, rows[0])[0]
            except GatewayError:  # e.g. the path now resolves outside the project: it cannot be served
                out[p] = "missing"
        return out


def describe_slice(sl: SourceSlice) -> dict[str, Any]:
    return {
        "path": sl.path, "start_line": sl.start_line, "end_line": sl.end_line, "total_lines": sl.total_lines,
        "freshness": sl.freshness, "served_from": sl.served_from, "truncated": sl.truncated,
        "redacted_secrets": sl.redacted, "token_estimate": sl.token_count, "index_hash": sl.index_hash,
        "slice_hash": sha256_text(sl.content), "notes": sl.notes,
    }
