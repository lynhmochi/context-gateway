"""Configuration: defaults < YAML/TOML file < environment variables (CG_SECTION__KEY=value)."""

from __future__ import annotations

import json
import logging
import os
import tomllib
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .errors import ConfigError


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StorageSettings(_Section):
    data_dir: str = ".context-gateway"  # relative paths resolve against the workspace (cwd) unless overridden
    db_filename: str = "gateway.db"
    busy_timeout_ms: int = 5000
    backup_before_migration: bool = True


class EmbeddingSettings(_Section):
    provider: Literal["hashing", "sentence-transformers", "openai-compatible", "none"] = "hashing"
    model: str | None = None  # provider-specific model name
    dim: int = Field(512, ge=16, le=4096)  # hashing embedder dimensionality
    base_url: str | None = None  # openai-compatible endpoint, e.g. http://localhost:11434/v1
    api_key_env: str = "OPENAI_API_KEY"
    batch_size: int = Field(32, ge=1, le=512)
    timeout_s: float = 10.0
    cache_enabled: bool = True
    cache_retention_days: int = Field(7, ge=0)  # unreferenced hashes only; 0 disables automatic eviction
    min_score: float | None = None  # override the provider's default semantic score floor
    vector_backend: Literal["bruteforce", "sqlite-vec", "ivf"] = "bruteforce"
    ivf_min_vectors: int = Field(20000, ge=1)  # ivf: spaces smaller than this are scanned exactly
    ivf_nlist: int = Field(0, ge=0, le=4096)  # ivf: number of clusters; 0 = about sqrt(n)
    ivf_nprobe: int = Field(0, ge=0, le=4096)  # ivf: clusters scanned per query; 0 = 25%, at least 4 (up to nlist)
    ivf_cache_mb: int = Field(64, ge=0, le=4096)  # ivf: memory for recently used candidate vectors (0 = read them from SQLite each query)


class TokenSettings(_Section):
    encoding: str = "cl100k_base"
    # offline: use tiktoken only if its encoding file is already cached; auto: may download; off: estimate only
    tiktoken_mode: Literal["offline", "auto", "off"] = "offline"
    chars_per_token: float = Field(4.0, gt=0.5, le=16)
    default_budget: int = Field(8000, ge=200)
    max_budget: int = Field(200_000, ge=1000)
    allocation: dict[str, float] = Field(
        default_factory=lambda: {
            "task_instructions": 0.15,
            "project_knowledge": 0.20,
            "code": 0.35,
            "historical": 0.10,
            "constraints": 0.10,
            "headroom": 0.10,
        }
    )
    # Hard per-category maximums in tokens (the allocation fractions above are soft targets whose unused share rolls
    # over). Optional items never push a category past its maximum; required items still do, with a warning.
    category_max: dict[str, int] = Field(default_factory=dict)

    @field_validator("category_max")
    @classmethod
    def _check_category_max(cls, v: dict[str, int]) -> dict[str, int]:
        allowed = ("task_instructions", "project_knowledge", "code", "historical", "constraints")
        for k, n in v.items():
            if k not in allowed:
                raise ValueError(f"unknown category {k!r} (valid: {', '.join(allowed)})")
            if n < 0:
                raise ValueError(f"maximum for {k!r} must be >= 0")
        return v


class IndexingSettings(_Section):
    exclude: list[str] = Field(default_factory=list)  # extra gitignore-style patterns
    include_extensions: list[str] | None = None  # None = all known text/code types
    respect_gitignore: bool = True
    skip_generated: bool = True
    max_file_bytes: int = 1_000_000
    max_files: int = 50_000
    chunk_max_chars: int = 2400
    chunk_min_chars: int = 500
    sensitive_patterns: list[str] = Field(
        default_factory=lambda: [
            ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa", "id_rsa.*", "id_dsa", "id_ed25519",
            "*.keystore", "*.jks", ".npmrc", ".pypirc", "credentials.json", "secrets.*",
        ]
    )
    watch: bool = False
    watch_debounce_s: float = 1.0
    git_diff: bool = True


class RetrievalSettings(_Section):
    default_limit: int = Field(10, ge=1, le=100)
    max_limit: int = Field(50, ge=1, le=500)
    candidate_multiplier: int = Field(4, ge=1, le=20)
    recency_half_life_days: float = 30.0
    weight_lexical: float = 0.55
    weight_semantic: float = 0.30
    weight_recency: float = 0.10
    weight_metadata: float = 0.05
    rerank: bool = True
    query_cache_size: int = 256
    max_response_tokens: int = 6000  # cap on content returned by one search/retrieve call
    max_full_source_tokens: int = 6000  # stage-4 full-source cap unless caller raises it explicitly


class SecuritySettings(_Section):
    allowed_roots: list[str] = Field(default_factory=list)  # empty = any existing directory may be registered
    redact_secrets: bool = True
    memory_secret_policy: Literal["redact", "reject", "allow"] = "redact"
    extra_secret_patterns: list[str] = Field(default_factory=list)
    wrap_untrusted: bool = True


class AnalyticsSettings(_Section):
    enabled: bool = True
    retention_days: int = 90


class CodeSettings(_Section):
    # opt-in local language server for position-based references; "off" keeps the lexical text search
    lsp: Literal["off", "pylsp"] = "off"
    lsp_timeout_s: float = Field(30.0, ge=1.0, le=600.0)
    # seconds a warm pylsp session (one per project root) is kept after its last request; 0 = one process per request
    lsp_idle_s: float = Field(120.0, ge=0.0, le=3600.0)


class AssemblySettings(_Section):
    max_chunks_per_source: int = Field(3, ge=1, le=50)
    # Unsafe experiment: source reflection and line numbers can distinguish brace-layout variants.
    experimental_brace_dedup: bool = False
    # Deprecated and ignored: similarity never removes an item (only certain copies are dropped).
    near_duplicate_threshold: float = Field(0.88, ge=0.5, le=1.0)
    min_relevance: float = Field(0.15, ge=0.0, le=1.0)  # profile-adjusted score floor for inclusion
    max_references: int = Field(8, ge=0, le=100)  # pointer-only entries per package
    pool_size: int = Field(12, ge=1, le=100)  # candidates fetched per category before budgeting
    # partial overrides of the built-in profiles, or new profiles:
    # {name: {allocation: {...}, kind_boost: {...}, weights: {...}, test_boost: 1.0, include_repo_map: false}}
    profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)
    verify_sources: bool = True
    # "fill" spends the budget on the best-ranked items; "compact" stops adding optional items whose score is far
    # below the best optional item or whose terms are mostly already in the package. Decision/constraint memories
    # are never gated; items flagged as differing variants of included text are not judged by term overlap.
    strategy: Literal["fill", "compact"] = "fill"
    compact_relative_floor: float = Field(0.5, ge=0.0, le=1.0)  # x the best optional item's adjusted score
    compact_min_novelty: float = Field(0.3, ge=0.0, le=1.0)  # share of an item's terms not yet in the package

    @field_validator("near_duplicate_threshold")
    @classmethod
    def _deprecated_threshold(cls, v: float) -> float:
        if v != 0.88:
            logging.getLogger("context_gateway.config").warning(
                "assembly.near_duplicate_threshold is deprecated and ignored: similar texts are flagged, never dropped")
        return v


class MemorySettings(_Section):
    # freshness half-lives (days) per memory level; memories are never deleted for age, only down-weighted
    half_life_days: dict[int, float] = Field(default_factory=lambda: {0: 3.0, 1: 120.0, 2: 365.0, 3: 365.0})
    stale_after_days: dict[int, float] = Field(default_factory=lambda: {0: 14.0, 1: 365.0, 2: 1095.0, 3: 1095.0})
    protected_kinds: list[str] = Field(default_factory=lambda: ["decision", "architecture", "constraint"])
    protected_min_level: int = Field(1, ge=0, le=3)
    max_content_chars: int = Field(20_000, ge=200)
    conflict_detection: bool = True
    conflict_topic_overlap: float = Field(0.3, ge=0.05, le=1.0)  # content-word Jaccard for "same topic"
    conflict_kinds: list[str] = Field(
        default_factory=lambda: ["decision", "constraint", "architecture", "convention", "interface", "dependency"]
    )
    always_include_importance: float = Field(0.8, ge=0.0, le=1.0)  # decision/constraint memories at/above this ride along in assemblies
    auto_task_memory: bool = True  # completed tasks with a summary become L2 "task" memories


class LoggingSettings(_Section):
    level: str = "INFO"
    json_format: bool = True


class ServerSettings(_Section):
    # lean: context_assemble returns the package as the raw text block plus a one-line footer, and a minimal
    # structuredContent (no receipt/omitted/timing). Measured on Copilot CLI 1.0.126-4, which forwards the text blocks
    # followed by the compact structuredContent. A host that forwards only structuredContent would not see the package.
    response_detail: Literal["full", "lean"] = "full"
    # core: register only server/runtime.py CORE_TOOLS, for MCP clients that load every tool definition upfront.
    tools: Literal["all", "core"] = "all"


class Settings(_Section):
    storage: StorageSettings = Field(default_factory=StorageSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    tokens: TokenSettings = Field(default_factory=TokenSettings)
    indexing: IndexingSettings = Field(default_factory=IndexingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    analytics: AnalyticsSettings = Field(default_factory=AnalyticsSettings)
    code: CodeSettings = Field(default_factory=CodeSettings)
    assembly: AssemblySettings = Field(default_factory=AssemblySettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

    def data_dir(self, base: Path | None = None) -> Path:
        home = os.environ.get("CONTEXT_GATEWAY_HOME")
        raw = Path(home) if home else Path(self.storage.data_dir)
        if not raw.is_absolute():
            raw = (base or Path.cwd()) / raw
        return raw

    def db_path(self, base: Path | None = None) -> Path:
        return self.data_dir(base) / self.storage.db_filename


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read_file(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
        data = tomllib.loads(text) if path.suffix == ".toml" else yaml.safe_load(text)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read config file {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"config file {path} must contain a mapping at the top level")
    return data


def _coerce_env(raw: str) -> Any:
    """Env values: ints, floats, true/false, JSON lists/objects; everything else stays a string
    (YAML would turn 'off'/'no' into booleans)."""
    s = raw.strip()
    low = s.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "~"):
        return None
    if s[:1] in "[{":
        try:
            return json.loads(s)
        except ValueError:
            return raw
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            continue
    return raw


def _env_overlay(env: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, raw in env.items():
        if not key.startswith("CG_"):
            continue
        parts = [p for p in key[3:].lower().split("__") if p]
        if len(parts) < 2:
            continue
        value = _coerce_env(raw)
        node = out
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return out


def discover_config(base: Path, explicit: str | Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    elif os.environ.get("CONTEXT_GATEWAY_CONFIG"):
        candidates.append(Path(os.environ["CONTEXT_GATEWAY_CONFIG"]))
    else:
        for name in ("context-gateway.yaml", "context-gateway.yml", "context-gateway.toml"):
            candidates.append(base / name)
        for name in ("config.yaml", "config.yml", "config.toml"):
            candidates.append(base / ".context-gateway" / name)
    for c in candidates:
        if c.is_file():
            return c
    if explicit or os.environ.get("CONTEXT_GATEWAY_CONFIG"):
        raise ConfigError(f"config file not found: {candidates[0]}")
    return None


def load_settings(
    config_path: str | Path | None = None, *, base: Path | None = None, env: dict[str, str] | None = None
) -> Settings:
    base = base or Path.cwd()
    env = dict(os.environ if env is None else env)
    data: dict[str, Any] = {}
    path = discover_config(base, config_path)
    if path:
        data = _read_file(path)
    data = _deep_merge(data, _env_overlay(env))
    if env.get("CONTEXT_GATEWAY_LOG_LEVEL"):
        data = _deep_merge(data, {"logging": {"level": env["CONTEXT_GATEWAY_LOG_LEVEL"]}})
    try:
        return Settings.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise ConfigError(f"invalid configuration: {problems}") from exc
