"""Typed tool output envelopes. Top-level fields are typed (so MCP clients get an output schema); nested
items stay open dicts and extra fields are allowed so engines can evolve without breaking clients."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Out(BaseModel):
    model_config = ConfigDict(extra="allow")


class SearchOut(Out):
    project_id: str
    query: str
    stage: str = Field(description="index | summary | chunk (progressive disclosure level)")
    mode: str = Field(description="retrieval mode actually used: hybrid | lexical | semantic")
    confidence: str = Field(description="high | medium | low | none - heuristic confidence in the top result")
    count: int
    results: list[dict[str, Any]]
    candidates_considered: int
    cache_hit: bool
    latency_ms: float
    token_method: str
    tokens_returned: int
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    omitted_item_ids: list[str] = Field(default_factory=list)


class RetrieveOut(Out):
    project_id: str
    stage: str
    items: list[dict[str, Any]]
    not_found: list[str] = Field(default_factory=list)
    tokens_returned: int
    token_method: str
    warnings: list[str] = Field(default_factory=list)


class SymbolOut(Out):
    project_id: str
    query: str
    results: list[dict[str, Any]]
    total_matches: int
    returned: int
    truncated: bool
    note: str = ""


class ReferencesOut(Out):
    project_id: str
    symbol: str
    references: list[dict[str, Any]]
    total: int
    returned: int
    truncated: bool
    by_type: dict[str, int]
    files: list[str]
    method: str
    note: str = ""


class RelatedOut(Out):
    project_id: str
    path: str
    related: list[dict[str, Any]]
    total_candidates: int
    method: str


class RepoMapOut(Out):
    project_id: str
    map: str
    files_total: int
    files_shown: int
    files_omitted: int
    token_estimate: int
    max_tokens: int
    token_method: str
    ranking: str
    warnings: list[str] = Field(default_factory=list)
