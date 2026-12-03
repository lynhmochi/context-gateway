"""Test doubles: a concept-aware embedder (synonyms), failing providers and a fake OpenAI-compatible HTTP server."""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Literal

from context_gateway.embeddings.base import EmbeddingProvider, ProviderStatus, l2_normalize
from context_gateway.errors import EmbeddingUnavailable
from context_gateway.util import stem

CONCEPTS = [
    {"retry", "reattempt", "again"},
    {"payment", "remittance", "pay"},
    {"fail", "unsuccessful", "failure", "failed"},
    {"login", "signin", "authenticate", "credential"},
    {"password", "passphrase", "secret"},
    {"token", "ticket"},
    {"database", "datastore", "storage"},
    {"invoice", "bill", "receipt"},
]
_WORD = re.compile(r"[a-z]+")


def _tokens(text: str) -> list[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).replace("_", " ")
    return [stem(w) for w in _WORD.findall(spaced.lower())]


_STEM_TO_CONCEPT = {stem(w): i for i, group in enumerate(CONCEPTS) for w in group}


class ConceptEmbedder(EmbeddingProvider):
    """Bag of concepts: synonyms share a dimension, so 'remittance' ~ 'payment'. Pure test fixture."""

    name = "fake-concept"
    min_score = 0.3
    full_score = 0.7

    def __init__(self) -> None:
        self.dim = len(CONCEPTS) + 1
        self.calls = 0

    @property
    def model_key(self) -> str:
        return "fake-concept-v1"

    def check(self) -> ProviderStatus:
        return ProviderStatus(True)

    def embed(self, texts: list[str], kind: Literal["document", "query"] = "document") -> list[list[float]]:
        self.calls += 1
        out = []
        for t in texts:
            vec = [0.0] * self.dim
            for tok in _tokens(t):
                idx = _STEM_TO_CONCEPT.get(tok)
                if idx is not None:
                    vec[idx] += 1.0
            vec[-1] = 0.01  # keeps empty-concept texts non-zero without creating similarity
            out.append(l2_normalize(vec))
        return out


class UnavailableProvider(EmbeddingProvider):
    name = "fake-unavailable"
    dim = 4

    @property
    def model_key(self) -> str:
        return "fake-unavailable"

    def check(self) -> ProviderStatus:
        return ProviderStatus(False, "model files not installed (simulated)")

    def embed(self, texts, kind="document"):
        raise EmbeddingUnavailable("model files not installed (simulated)")


class FlakyProvider(ConceptEmbedder):
    """Passes check() but raises on embed(): a network provider whose endpoint went away."""

    name = "fake-flaky"

    def __init__(self) -> None:
        super().__init__()
        self.broken = False

    def embed(self, texts, kind="document"):
        if self.broken:
            raise EmbeddingUnavailable("connection refused (simulated)")
        return super().embed(texts, kind)


class FakeEmbeddingServer:
    """Minimal OpenAI-compatible POST /v1/embeddings endpoint backed by ConceptEmbedder."""

    def __init__(self) -> None:
        inner = ConceptEmbedder()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
                outer.requests += 1
                data = [{"index": i, "embedding": v} for i, v in enumerate(inner.embed(inputs))]
                raw = json.dumps({"data": data}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):  # silence
                pass

        self.requests = 0
        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
