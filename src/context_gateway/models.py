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
    unlisted_results: int = Field(0, description="lower-ranked results not listed because max_response_tokens was reached")


class RetrieveOut(Out):
    project_id: str
    stage: str
    items: list[dict[str, Any]]
    not_found: list[str] = Field(default_factory=list)
    unlisted_items: int = Field(0, description="requested items not returned, not even as pointers, because max_tokens was reached")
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


class AssembleOut(Out):
    package_id: str = Field(description="Receipt id; pass it in previous_context_ids of a later call to skip what was already delivered.")
    project_id: str
    profile: str
    status: str = Field(description="ok | over_budget (required content alone exceeds the budget) | empty (nothing relevant found)")
    text: str | None = Field(default=None, description="The ready-to-use context package (omitted when output='structured').")
    sections: list[dict[str, Any]] | None = Field(default=None, description="Structured items per section (when output is 'structured' or 'both').")
    budget: dict[str, Any]
    receipt: dict[str, Any]
    omitted: list[dict[str, Any]] = Field(default_factory=list)
    omitted_count: int = 0
    deduplicated: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    timing: dict[str, Any] = Field(default_factory=dict)


class DiffOut(Out):
    project_id: str
    package_id: str
    compared_with: str
    mode: str
    package_created_at: str | None = None
    changed: bool
    added: list[dict[str, Any]]
    removed: list[dict[str, Any]]
    updated: list[dict[str, Any]]
    unchanged_count: int
    unchanged: list[str] = Field(default_factory=list)
    update_tokens: int
    token_method: str
    hint: str = ""


class ExplainOut(Out):
    project_id: str
    package_id: str | None = None
    explanation: dict[str, Any] = Field(default_factory=dict)
    item: dict[str, Any] | None = None
    recent_packages: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class TokenEstimateOut(Out):
    project_id: str | None = None
    items: list[dict[str, Any]]
    total_tokens: int
    token_method: str
    is_estimate: bool = True
    note: str


class BudgetCheckOut(Out):
    project_id: str
    token_budget: int
    usable_budget: int
    headroom: int
    total_tokens: int
    fits: bool
    remaining: int
    utilization: float
    categories: dict[str, Any] = Field(default_factory=dict)
    items: list[dict[str, Any]] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    token_method: str
    note: str


class DedupOut(Out):
    project_id: str
    unique: list[dict[str, Any]]
    duplicates: list[dict[str, Any]]
    similar_but_different: list[dict[str, Any]]
    already_supplied: list[dict[str, Any]]
    tokens_before: int
    tokens_after: int
    tokens_saved: int
    token_method: str
    warnings: list[str] = Field(default_factory=list)


class UsageReportOut(Out):
    project_id: str
    window: dict[str, Any]
    token_method: str
    retrieval: dict[str, Any]
    assembly: dict[str, Any]
    sources_used: dict[str, Any]
    duplicates_avoided: dict[str, Any]
    estimated_savings: dict[str, Any]
    tool_calls: dict[str, Any]
    client_reported_usage: dict[str, Any]
    notes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
