"""Resolve import targets to indexed file paths (best effort; unresolved imports are treated as external)."""

from __future__ import annotations

import posixpath
from collections.abc import Iterable

from .symbols import ImportDraft

_JS_EXTS = ("", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".d.ts", ".vue", ".svelte")
_JS_INDEX = ("/index.ts", "/index.tsx", "/index.js", "/index.jsx", "/index.mjs")


class ImportResolver:
    def __init__(self, paths: Iterable[str]):
        self.paths = set(paths)
        self._tails: dict[str, list[str]] = {}
        for p in self.paths:
            base, ext = posixpath.splitext(p)
            if ext not in (".py", ".pyi", ".java", ".kt", ".scala", ".rs", ".go", ".cs"):
                continue
            if posixpath.basename(base) == "__init__":
                base = posixpath.dirname(base)
            segs = base.split("/")
            for i in range(len(segs)):
                self._tails.setdefault("/".join(segs[i:]), []).append(p)

    def _tail_lookup(self, key: str, source_path: str) -> str | None:
        cands = self._tails.get(key, [])
        if not cands:
            return None
        src_dir = posixpath.dirname(source_path)
        return max(cands, key=lambda c: (len(posixpath.commonprefix([posixpath.dirname(c), src_dir])), -len(c)))

    def resolve(self, source_path: str, language: str | None, imp: ImportDraft) -> str | None:
        try:
            if language == "python":
                return self._python(source_path, imp)
            if language in ("javascript", "typescript", "vue", "svelte"):
                return self._js(source_path, imp.target)
            if language in ("java", "kotlin", "scala", "csharp"):
                return self._tail_lookup(imp.target.replace(".", "/"), source_path)
            if language in ("c", "cpp"):
                return self._relative(source_path, imp.target) or self._exact_tail(imp.target)
            if language == "ruby":
                return self._relative(source_path, imp.target, (".rb", "")) or self._exact_tail(imp.target + ".rb")
            if language == "rust":
                d = posixpath.dirname(source_path)
                for cand in (f"{d}/{imp.target}.rs", f"{d}/{imp.target}/mod.rs"):
                    if cand.lstrip("/") in self.paths:
                        return cand.lstrip("/")
                return None
            if language == "markdown":
                return self._relative(source_path, imp.target)
            if language == "go":
                tail = "/".join(imp.target.split("/")[-2:])
                for p in sorted(self.paths):
                    if p.endswith(".go") and posixpath.dirname(p).endswith(tail):
                        return p
        except (ValueError, IndexError):
            return None
        return None

    def _exact_tail(self, rel: str) -> str | None:
        rel = rel.lstrip("./")
        for p in self.paths:
            if p == rel or p.endswith("/" + rel):
                return p
        return None

    def _relative(self, source_path: str, target: str, exts: tuple[str, ...] = ("",)) -> str | None:
        joined = posixpath.normpath(posixpath.join(posixpath.dirname(source_path), target))
        for e in exts:
            if joined + e in self.paths:
                return joined + e
        return None

    def _js(self, source_path: str, spec: str) -> str | None:
        if not spec.startswith("."):
            return None
        base = posixpath.normpath(posixpath.join(posixpath.dirname(source_path), spec))
        for ext in _JS_EXTS:
            if base + ext in self.paths:
                return base + ext
        for idx in _JS_INDEX:
            if base + idx in self.paths:
                return base + idx
        stem, ext = posixpath.splitext(base)  # TS ESM style: import './a.js' -> a.ts
        if ext in (".js", ".jsx", ".mjs"):
            for e2 in (".ts", ".tsx"):
                if stem + e2 in self.paths:
                    return stem + e2
        return None

    def _python(self, source_path: str, imp: ImportDraft) -> str | None:
        names = imp.names or [""]
        if imp.level > 0:
            base = posixpath.dirname(source_path)
            for _ in range(imp.level - 1):
                base = posixpath.dirname(base)
            mod_path = posixpath.join(base, imp.target.replace(".", "/")) if imp.target else base
            mod_path = posixpath.normpath(mod_path)
            for n in names:
                for cand in (f"{mod_path}/{n}.py", f"{mod_path}/{n}/__init__.py") if n else ():
                    if cand in self.paths:
                        return cand
            for cand in (f"{mod_path}.py", f"{mod_path}/__init__.py"):
                if cand in self.paths:
                    return cand
            return None
        dotted = imp.target.replace(".", "/")
        if not dotted:
            return None
        for n in names:
            if n and n != "*":
                hit = self._tail_lookup(f"{dotted}/{n}", source_path)
                if hit:
                    return hit
        return self._tail_lookup(dotted, source_path)
