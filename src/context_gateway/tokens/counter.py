"""Token counting. Uses tiktoken when its encoding is already cached (or downloading is allowed); otherwise a
documented chars-per-token heuristic. Output is ALWAYS an estimate for the target model and labelled as such."""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from ..log import get_logger

log = get_logger("tokens")

_BASE = "https://openaipublic.blob.core.windows.net/encodings"
_ENCODING_FILES = {
    "cl100k_base": f"{_BASE}/cl100k_base.tiktoken",
    "o200k_base": f"{_BASE}/o200k_base.tiktoken",
    "p50k_base": f"{_BASE}/p50k_base.tiktoken",
    "r50k_base": f"{_BASE}/r50k_base.tiktoken",
}
_HUGE_TEXT = 2_000_000  # beyond this, tiktoken is skipped for speed and the heuristic is used


def tiktoken_cache_file(encoding: str) -> Path | None:
    url = _ENCODING_FILES.get(encoding)
    if not url:
        return None
    base = os.environ.get("TIKTOKEN_CACHE_DIR") or os.environ.get("DATA_GYM_CACHE_DIR")
    cache_dir = Path(base) if base else Path(tempfile.gettempdir()) / "data-gym-cache"
    return cache_dir / hashlib.sha1(url.encode()).hexdigest()


class TokenCounter:
    def __init__(self, encoding: str = "cl100k_base", mode: str = "offline", chars_per_token: float = 4.0):
        self.encoding_name = encoding
        self.mode = mode
        self.chars_per_token = chars_per_token
        self._enc: Any = None
        self.fallback_reason: str | None = None
        if mode == "off":
            self.fallback_reason = "tiktoken disabled by configuration (tokens.tiktoken_mode=off)"
        else:
            self._try_load()

    def _try_load(self) -> None:
        try:
            import tiktoken
        except ImportError:
            self.fallback_reason = "tiktoken is not installed"
            return
        if self.mode == "offline":
            cache = tiktoken_cache_file(self.encoding_name)
            if cache is None or not cache.exists():
                self.fallback_reason = (
                    f"tiktoken encoding {self.encoding_name!r} is not cached locally; "
                    "set tokens.tiktoken_mode=auto to let tiktoken download it once, or accept the heuristic"
                )
                return
        try:
            self._enc = tiktoken.get_encoding(self.encoding_name)
        except Exception as exc:  # network failure, unknown encoding, corrupt cache: degrade, never crash
            self.fallback_reason = f"tiktoken encoding {self.encoding_name!r} could not be loaded: {exc}"
            log.warning("tiktoken unavailable, using heuristic", extra={"reason": self.fallback_reason})

    @property
    def uses_tiktoken(self) -> bool:
        return self._enc is not None

    @property
    def method(self) -> str:
        if self._enc is not None:
            return f"tiktoken:{self.encoding_name}"
        return f"heuristic:chars/{self.chars_per_token:g}"

    @property
    def label(self) -> str:
        if self._enc is not None:
            return (
                f"ESTIMATE via tiktoken {self.encoding_name} (exact for OpenAI models using this encoding, "
                "approximate for other models)"
            )
        return f"ESTIMATE via heuristic ceil(chars/{self.chars_per_token:g}); typical error +/-25% on prose, more on code"

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._enc is not None and len(text) <= _HUGE_TEXT:
            try:
                return len(self._enc.encode(text, disallowed_special=()))
            except Exception:  # pragma: no cover - defensive; fall through to the heuristic
                pass
        return math.ceil(len(text) / self.chars_per_token)

    def count_many(self, texts: list[str]) -> list[int]:
        return [self.count(t) for t in texts]

    def truncate(self, text: str, max_tokens: int) -> tuple[str, bool]:
        """Cut text to at most max_tokens (by this counter), preferring a line boundary. Returns (text, truncated)."""
        if max_tokens <= 0:
            return "", bool(text)
        if self.count(text) <= max_tokens:
            return text, False
        lo, hi = 0, len(text)
        while lo < hi:  # binary search for the longest prefix that fits
            mid = (lo + hi + 1) // 2
            if self.count(text[:mid]) <= max_tokens:
                lo = mid
            else:
                hi = mid - 1
        cut = text[:lo]
        nl = cut.rfind("\n")
        if nl > len(cut) * 0.6:
            cut = cut[:nl]
        return cut, True

    def describe(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "uses_tiktoken": self.uses_tiktoken,
            "label": self.label,
            "fallback_reason": self.fallback_reason,
        }


def warm_tiktoken(encoding: str) -> str:
    import tiktoken

    tiktoken.get_encoding(encoding)
    cache = tiktoken_cache_file(encoding)
    return str(cache) if cache else "(cache location unknown)"
