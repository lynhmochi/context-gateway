"""Small shared helpers: ids, hashing, time, text normalisation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any

PROJECT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,62}$")

STOPWORDS = frozenset(
    """a an and are as at be but by for from has have how i if in into is it its of on or that the their then
    there these this to was were what when where which who will with you your we our us do does did can could
    should would not no yes so than too very just about also any all each other some such only own same""".split()
)

_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")


def now() -> float:
    return time.time()


def iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def stable_ref(prefix: str, *parts: object) -> str:
    raw = "\x00".join(str(p) for p in parts)
    return f"{prefix}_{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:12]}"


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9_.-]+", "-", name.strip().lower()).strip("-.")
    return (slug or "project")[:63]


def jdumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True, default=str)


def jloads(text: str | None, default: Any = None) -> Any:
    if not text:
        return default
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return default


def split_identifier(token: str) -> list[str]:
    """`getUserByID` / `get_user_by_id` -> ['get', 'user', 'by', 'id'] (lower-cased)."""
    parts: list[str] = []
    for chunk in token.split("_"):
        if chunk:
            parts.extend(m.group(0).lower() for m in _CAMEL_RE.finditer(chunk))
    return parts


def words(text: str) -> list[str]:
    """Lower-cased word tokens with identifier parts expanded (original identifier kept too)."""
    out: list[str] = []
    for m in _WORD_RE.finditer(text):
        tok = m.group(0)
        low = tok.lower()
        parts = split_identifier(tok)
        if len(parts) > 1:
            out.append(low)
            out.extend(parts)
        else:
            out.append(low)
    return out


def content_words(text: str) -> list[str]:
    return [w for w in words(text) if w not in STOPWORDS and len(w) > 1]


_SUFFIXES = ("ations", "ation", "ingly", "ings", "ing", "edly", "ied", "ies", "ed", "es", "ly", "s")


def stem(tok: str) -> str:
    """Very light suffix stripper (not Porter); used for approximate matching only."""
    if len(tok) <= 4:
        return tok
    for suf in _SUFFIXES:
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: -len(suf)]
    return tok


def normalize_text(text: str) -> str:
    """Whitespace/case/punctuation-insensitive form used for normalized-hash dedup."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def pid_alive(pid: int) -> bool:
    """Is a process with this pid running? (never uses os.kill on Windows: signal 0 would terminate it)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
