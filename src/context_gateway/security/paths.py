"""Path-traversal protection and workspace-boundary enforcement."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath

from ..errors import InvalidInput, PathViolation


class PathGuard:
    def __init__(self, allowed_roots: list[str] | None = None):
        self.allowed_roots = [Path(p).resolve() for p in (allowed_roots or [])]

    def validate_root(self, root: str | Path) -> Path:
        """A project root must exist, be a directory, not be a filesystem root, and sit inside allowed_roots."""
        text = str(root)
        if "\x00" in text:
            raise InvalidInput("root path contains a NUL byte")
        p = Path(text).expanduser()
        if not p.is_absolute():
            p = Path.cwd() / p
        try:
            resolved = p.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise InvalidInput(f"project root does not exist: {text}", hint="pass an existing directory") from exc
        if not resolved.is_dir():
            raise InvalidInput(f"project root is not a directory: {resolved}")
        if resolved == Path(resolved.anchor):
            raise PathViolation("refusing to register a filesystem root as a project")
        if self.allowed_roots and not any(resolved.is_relative_to(a) for a in self.allowed_roots):
            raise PathViolation(
                f"{resolved} is outside the configured allowed_roots",
                hint="add its parent to security.allowed_roots in the gateway config",
            )
        return resolved

    def resolve_in_project(self, root: Path, rel: str | Path) -> Path:
        """Resolve a caller-supplied path against the project root; reject anything that escapes it."""
        text = str(rel)
        if "\x00" in text:
            raise InvalidInput("path contains a NUL byte")
        if not text.strip():
            raise InvalidInput("path is empty")
        candidate = Path(text)
        if candidate.is_absolute() or candidate.drive:
            target = candidate
        else:
            target = root / candidate
        # ':' beyond the drive letter indicates NTFS alternate data streams
        if os.name == "nt" and ":" in str(target)[len(target.anchor) :]:
            raise PathViolation(f"suspicious path component in {text!r}")
        try:
            resolved = target.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise InvalidInput(f"cannot resolve path {text!r}: {exc}") from exc
        root_resolved = root.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise PathViolation(
                f"path {text!r} resolves outside the project workspace",
                hint="only paths inside the registered project root are accessible",
            )
        return resolved

    @staticmethod
    def relative_posix(root: Path, path: Path) -> str:
        return PurePosixPath(path.resolve().relative_to(root.resolve())).as_posix()

    @staticmethod
    def normalize_rel(rel: str) -> str:
        """Normalise a caller-supplied project-relative path for lookups (posix, no leading ./)."""
        norm = PurePosixPath(rel.replace("\\", "/"))
        parts = [p for p in norm.parts if p not in (".", "")]
        if ".." in parts:
            raise PathViolation(f"path {rel!r} contains '..'")
        return "/".join(parts)
