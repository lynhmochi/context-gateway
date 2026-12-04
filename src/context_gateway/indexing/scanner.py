"""Repository walking with .gitignore + configuration exclusions. Never follows symlinks, never descends into
dependency/generated directories."""

from __future__ import annotations

import fnmatch
import os
import stat
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pathspec

from ..config import IndexingSettings
from ..errors import PathViolation

DEFAULT_EXCLUDE_DIRS = frozenset(
    {
        ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache", ".pytest_cache",
        ".ruff_cache", ".tox", "dist", "build", ".next", ".nuxt", "coverage", "htmlcov", ".idea",
        ".context-gateway", "bower_components", "site-packages", ".gradle", ".terraform", ".eggs", ".cache",
        ".nyc_output", ".parcel-cache", ".turbo", ".svelte-kit", ".angular",
    }
)
DEFAULT_EXCLUDE_FILE_PATTERNS = (
    "*.min.js", "*.min.css", "*.map", "*.lock", "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "Cargo.lock", "composer.lock", "Gemfile.lock", "go.sum", "*.pyc", "*.pyo", "*.egg-info", ".DS_Store", "Thumbs.db",
    "*.bundle.js", "*.chunk.js",
)
BINARY_EXTENSIONS = frozenset(
    ".png .jpg .jpeg .gif .bmp .ico .webp .svgz .tiff .psd .pdf .zip .tar .gz .tgz .bz2 .xz .7z .rar .jar .war .whl "
    ".so .dll .dylib .exe .bin .o .a .lib .class .pyd .woff .woff2 .ttf .otf .eot .mp3 .mp4 .mov .avi .wav .flac "
    ".ogg .webm .sqlite .db .sqlite3 .pickle .pkl .npy .npz .parquet .onnx .pt .pth .safetensors .gguf .wasm .dmp "
    ".iso .dat .pack .idx".split()
)


@dataclass
class FileEntry:
    rel: str
    abs: Path
    size: int
    mtime_ns: int


@dataclass
class ScanResult:
    files: list[FileEntry] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)
    truncated: bool = False


class IgnoreRules:
    def __init__(self, root: Path, settings: IndexingSettings):
        self.root = root
        self.settings = settings
        self._extra = pathspec.GitIgnoreSpec.from_lines(settings.exclude) if settings.exclude else None
        self._exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in (settings.include_extensions or [])}
        self._gitignore_cache: dict[str, pathspec.GitIgnoreSpec | None] = {}

    def _gitignore_for(self, rel_dir: str) -> pathspec.GitIgnoreSpec | None:
        if rel_dir in self._gitignore_cache:
            return self._gitignore_cache[rel_dir]
        spec = None
        gi = self.root / rel_dir / ".gitignore" if rel_dir else self.root / ".gitignore"
        try:
            if gi.is_file():
                spec = pathspec.GitIgnoreSpec.from_lines(gi.read_text(encoding="utf-8", errors="replace").splitlines())
        except OSError:
            spec = None
        self._gitignore_cache[rel_dir] = spec
        return spec

    def gitignored(self, rel: str, is_dir: bool) -> bool:
        """Check `rel` (posix, root-relative) against every ancestor .gitignore."""
        if not self.settings.respect_gitignore:
            return False
        parts = rel.split("/")
        ignored = False
        for depth in range(len(parts)):
            base = "/".join(parts[:depth])
            spec = self._gitignore_for(base)
            if spec is None:
                continue
            sub = "/".join(parts[depth:]) + ("/" if is_dir and depth == len(parts) - 1 else "")
            result = spec.check_file(sub)
            if result.include is not None:
                ignored = bool(result.include)
        return ignored

    def dir_skip_reason(self, rel: str, name: str) -> str | None:
        if name in DEFAULT_EXCLUDE_DIRS or name.endswith(".egg-info"):
            return "default_excluded_dir"
        if name == "target" and any((self.root / Path(rel).parent / m).exists() for m in ("Cargo.toml", "pom.xml")):
            return "default_excluded_dir"
        if self._extra and self._extra.match_file(rel + "/"):
            return "config_excluded"
        if self.gitignored(rel, True):
            return "gitignored"
        return None

    def file_skip_reason(self, rel: str, name: str) -> str | None:
        low = name.lower()
        ext = os.path.splitext(low)[1]
        if ext in BINARY_EXTENSIONS:
            return "binary_extension"
        if any(fnmatch.fnmatch(low, p.lower()) for p in DEFAULT_EXCLUDE_FILE_PATTERNS):
            return "generated_or_lock"
        if any(fnmatch.fnmatch(low, p.lower()) for p in self.settings.sensitive_patterns):
            return "sensitive_file"
        if self._exts and ext not in self._exts:
            return "extension_not_included"
        if self._extra and self._extra.match_file(rel):
            return "config_excluded"
        if self.gitignored(rel, False):
            return "gitignored"
        return None


def scan(root: Path, rules: IgnoreRules, max_files: int) -> ScanResult:
    res = ScanResult()

    def walk(abs_dir: Path, rel_dir: str) -> bool:
        try:
            entries = sorted(os.scandir(abs_dir), key=lambda e: e.name)
        except OSError:
            res.skipped["unreadable_dir"] += 1
            return True
        for e in entries:
            rel = f"{rel_dir}/{e.name}" if rel_dir else e.name
            try:
                if e.is_symlink() or e.is_junction():  # junctions (Windows) are not symlinks but also escape the root
                    res.skipped["symlink"] += 1
                    continue
                if e.is_dir(follow_symlinks=False):
                    reason = rules.dir_skip_reason(rel, e.name)
                    if reason:
                        res.skipped[reason] += 1
                        continue
                    if not walk(Path(e.path), rel):
                        return False
                elif e.is_file(follow_symlinks=False):
                    reason = rules.file_skip_reason(rel, e.name)
                    if reason:
                        res.skipped[reason] += 1
                        continue
                    if len(res.files) >= max_files:
                        res.truncated = True
                        return False
                    st = e.stat(follow_symlinks=False)
                    res.files.append(FileEntry(rel, Path(e.path), st.st_size, st.st_mtime_ns))
            except OSError:
                res.skipped["unreadable_file"] += 1
        return True

    walk(root, "")
    return res


_JUNCTION_TAG = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)


def _is_link(p: Path) -> bool:
    return p.is_symlink() or p.is_junction()


def _lstat_link(path: str) -> tuple[bool, os.stat_result]:
    st = os.lstat(path)
    return stat.S_ISLNK(st.st_mode) or getattr(st, "st_reparse_tag", 0) == _JUNCTION_TAG, st


def read_unlinked(entry: FileEntry) -> bytes:
    """Read a discovered file without following links. Discovery skips symlinks/junctions, but a path component can be
    replaced by one before the read: refuse when a component below the root is now a link, or when the opened handle
    is not the file at that path (swapped and restored). A multi-swap race within these few calls remains possible."""
    parts = entry.rel.split("/")
    path = str(entry.abs.parents[len(parts) - 1])
    with open(entry.abs, "rb") as f:
        opened = os.fstat(f.fileno())
        for part in parts:
            path = os.path.join(path, part)
            linked, st = _lstat_link(path)
            if linked:
                break
        if linked or not os.path.samestat(opened, st):
            raise PathViolation(f"{entry.rel!r} is now reached through a symlink or junction; links are not followed")
        return f.read()


def iter_changed_candidates(root: Path, rules: IgnoreRules, rels: list[str]) -> Iterator[tuple[str, FileEntry | None]]:
    """For watcher-driven updates: yield (rel, FileEntry|None). None means missing/excluded now."""
    for rel in rels:
        p = root / rel
        parts = rel.split("/")
        blocked = any(rules.dir_skip_reason("/".join(parts[: i + 1]), parts[i]) for i in range(len(parts) - 1))
        linked = any(_is_link(root.joinpath(*parts[: i + 1])) for i in range(len(parts)))
        if blocked or linked or rules.file_skip_reason(rel, parts[-1]) or not p.is_file():
            yield rel, None
            continue
        try:
            st = p.stat()
        except OSError:
            yield rel, None
            continue
        yield rel, FileEntry(rel, p, st.st_size, st.st_mtime_ns)
