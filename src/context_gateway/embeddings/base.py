"""Embedding provider interface and vector packing helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from array import array
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ProviderStatus:
    available: bool
    reason: str | None = None


class EmbeddingProvider(ABC):
    """Turns text into dense vectors. Implementations must be deterministic for a given model_key."""

    name: str = "provider"
    dim: int = 0
    # cosine similarity at/below `min_score` is treated as "no semantic relation"; `full_score` maps to relevance 1.0
    min_score: float = 0.25
    full_score: float = 0.70

    @property
    @abstractmethod
    def model_key(self) -> str:
        """Identifies the vector space; vectors from different keys are never compared."""

    @abstractmethod
    def check(self) -> ProviderStatus:
        """Cheap availability probe (must not raise)."""

    @abstractmethod
    def embed(self, texts: list[str], kind: Literal["document", "query"] = "document") -> list[list[float]]:
        """Return one L2-normalised vector per text. Raise EmbeddingUnavailable when the backend cannot serve."""

    def shares_features(self, query: str, text: str) -> bool:
        """Guard for semantic-only hits. Neural providers return True; the hashing embedder uses it to drop
        hits that are pure hash collisions."""
        return True


def pack(vec: list[float] | array) -> bytes:
    arr = vec if isinstance(vec, array) else array("f", vec)
    return arr.tobytes()


def unpack(blob: bytes) -> array:
    arr = array("f")
    arr.frombytes(blob)
    return arr


def l2_normalize(vec: list[float]) -> list[float]:
    norm = sum(x * x for x in vec) ** 0.5
    return [x / norm for x in vec] if norm > 0 else vec
