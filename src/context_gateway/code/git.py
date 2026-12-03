"""Read-only git helpers (changed files). Degrades gracefully when git or a repository is absent."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from ..errors import InvalidInput

_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./~^@{}-]{0,100}$")
_TIMEOUT_S = 10


def _git(root: Path, *args: str) -> tuple[int, str]:
    try:
        proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
            ["git", "-C", str(root), *args], capture_output=True, text=True, timeout=_TIMEOUT_S, encoding="utf-8", errors="replace"
        )
    except (OSError, subprocess.SubprocessError):
        return 127, ""
    return proc.returncode, proc.stdout


def is_git_repo(root: Path) -> bool:
    code, out = _git(root, "rev-parse", "--is-inside-work-tree")
    return code == 0 and out.strip() == "true"


def changed_files(root: Path, base: str | None = None) -> tuple[set[str] | None, str | None]:
    """Paths (posix, relative to `root`) modified in the working tree, or vs `base`. `root` may be a subdirectory of
    the git toplevel. Returns (paths or None when unavailable, reason)."""
    if base is not None and not _REF_RE.match(base):
        raise InvalidInput(f"invalid git ref {base!r}")
    if not is_git_repo(root):
        return None, "not a git repository (or git is not installed)"
    _, prefix_out = _git(root, "rev-parse", "--show-prefix")
    prefix = prefix_out.strip().replace("\\", "/")
    paths: set[str] = set()
    code, out = _git(root, "status", "--porcelain", "-z", "--untracked-files=all")
    if code != 0:
        return None, "git status failed"
    entries = out.split("\0")
    i = 0
    while i < len(entries):
        e = entries[i]
        i += 1
        if len(e) < 4:
            continue
        status, path = e[:2], e[3:].replace("\\", "/")
        if "R" in status or "C" in status:
            i += 1  # the following NUL field is the rename source
        if not prefix:
            paths.add(path)
        elif path.startswith(prefix):
            paths.add(path[len(prefix) :])
    if base:
        code, out = _git(root, "diff", "--name-only", "--relative", "-z", f"{base}...HEAD")
        if code != 0:
            code, out = _git(root, "diff", "--name-only", "--relative", "-z", base)
        if code != 0:
            return None, f"git diff against {base!r} failed (unknown ref?)"
        paths.update(p.replace("\\", "/") for p in out.split("\0") if p)
    return paths, None
