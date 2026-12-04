"""Optional embedding providers. Both fail gracefully: `check()` reports why they are unavailable and `embed()`
raises EmbeddingUnavailable, which the EmbeddingService converts into a lexical-only fallback plus a warning."""

from __future__ import annotations

import json
import importlib
import os
import time
import urllib.error
import urllib.request
from typing import Any, Literal

from ..config import EmbeddingSettings
from ..errors import ConfigError, EmbeddingUnavailable
from .base import EmbeddingProvider, ProviderStatus, l2_normalize
from .hashing import HashingEmbedder


class SentenceTransformersProvider(EmbeddingProvider):
    """Local neural embeddings via the optional `sentence-transformers` package (extra: embeddings-local)."""

    name = "sentence-transformers"
    min_score = 0.30
    full_score = 0.75
    retry_s = 30.0  # a failed import/model load is retried after this long (dependency installed, network back)

    def __init__(self, model: str | None):
        self.model_name = model or "sentence-transformers/all-MiniLM-L6-v2"
        self.dim = 0
        self._model: Any = None
        self._error: str | None = None
        self._failed_at = 0.0

    @property
    def model_key(self) -> str:
        return f"st-{self.model_name}"

    def _load(self) -> None:
        if self._model is not None:
            return
        if self._error is not None and time.monotonic() - self._failed_at < self.retry_s:
            return
        if self._error is not None:
            importlib.invalidate_caches()  # a dependency installed since the failure must be importable
        self._error = None
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError:
            self._fail("sentence-transformers is not installed (pip install 'context-gateway[embeddings-local]')")
            return
        try:
            model = SentenceTransformer(self.model_name)
            dimension = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
            self.dim = int(dimension() or 0)
            self._model = model
        except Exception as exc:  # model download/offline failures surface here
            self._fail(f"cannot load model {self.model_name!r}: {exc}")

    def _fail(self, reason: str) -> None:
        self._error, self._failed_at = reason, time.monotonic()

    def check(self) -> ProviderStatus:
        self._load()
        return ProviderStatus(self._model is not None, self._error)

    def embed(self, texts: list[str], kind: Literal["document", "query"] = "document") -> list[list[float]]:
        self._load()
        if self._model is None:
            raise EmbeddingUnavailable(self._error or "sentence-transformers unavailable")
        try:
            vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        except Exception as exc:
            raise EmbeddingUnavailable(f"sentence-transformers failed: {exc}") from exc
        return [list(map(float, v)) for v in vecs]


class OpenAICompatibleProvider(EmbeddingProvider):
    """Any server exposing POST {base_url}/embeddings in the OpenAI format (OpenAI, Ollama, LM Studio, vLLM...)."""

    name = "openai-compatible"
    min_score = 0.30
    full_score = 0.75

    def __init__(self, base_url: str | None, model: str | None, api_key_env: str, timeout_s: float):
        if not base_url:
            raise ConfigError("embedding.base_url is required for the openai-compatible provider")
        self.base_url = base_url.rstrip("/")
        self.model_name = model or "text-embedding-3-small"
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.dim = 0

    @property
    def model_key(self) -> str:
        return f"oai-{self.model_name}"

    def check(self) -> ProviderStatus:
        # a real probe would cost a network call per check; availability is learned from actual embed() calls
        return ProviderStatus(True)

    def embed(self, texts: list[str], kind: Literal["document", "query"] = "document") -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        body = json.dumps({"model": self.model_name, "input": texts}).encode("utf-8")
        req = urllib.request.Request(f"{self.base_url}/embeddings", data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310 - user-configured endpoint
                payload = json.loads(resp.read().decode("utf-8"))
            rows = sorted(payload["data"], key=lambda r: r.get("index", 0))
            vecs = [l2_normalize([float(x) for x in r["embedding"]]) for r in rows]
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, TypeError) as exc:
            raise EmbeddingUnavailable(f"embedding endpoint {self.base_url} failed: {exc}") from exc
        if len(vecs) != len(texts):
            raise EmbeddingUnavailable(f"embedding endpoint returned {len(vecs)} vectors for {len(texts)} inputs")
        if vecs:
            self.dim = len(vecs[0])
        return vecs


class DisabledProvider(EmbeddingProvider):
    name = "none"
    dim = 0

    @property
    def model_key(self) -> str:
        return "none"

    def check(self) -> ProviderStatus:
        return ProviderStatus(False, "semantic search disabled by configuration (embedding.provider: none)")

    def embed(self, texts: list[str], kind: Literal["document", "query"] = "document") -> list[list[float]]:
        raise EmbeddingUnavailable("semantic search disabled by configuration")


def build_provider(cfg: EmbeddingSettings) -> EmbeddingProvider:
    prov: EmbeddingProvider
    if cfg.provider == "hashing":
        prov = HashingEmbedder(cfg.dim)
    elif cfg.provider == "sentence-transformers":
        prov = SentenceTransformersProvider(cfg.model)
    elif cfg.provider == "openai-compatible":
        prov = OpenAICompatibleProvider(cfg.base_url, cfg.model, cfg.api_key_env, cfg.timeout_s)
    else:
        prov = DisabledProvider()
    if cfg.min_score is not None:
        prov.min_score = cfg.min_score
    return prov
