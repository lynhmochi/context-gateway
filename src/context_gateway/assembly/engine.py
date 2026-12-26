"""Context assembly: task in, compact budgeted package + receipt out (SPEC 3.4-3.7, 5).

Pipeline: retrieve per category -> profile-adjust scores -> drop already-supplied / duplicate / low-relevance
items -> allocate the token budget per category (required content first, never truncated) -> degrade items that do
not fit (full -> condensed -> reference -> omitted, always reported) -> roll unused budget over to the best leftovers
-> render -> enforce the budget on the *rendered* text -> persist a receipt.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..code.intel import CodeIntel, is_test_path
from ..config import Settings
from ..errors import InvalidInput
from ..retrieval.engine import RetrievalEngine
from ..retrieval.types import Candidate, Filters
from ..storage.scope import ProjectScope
from ..tokens.counter import TokenCounter
from ..util import iso, new_id, now, sha256_text
from .dedup import EXPERIMENTAL_BRACE_DEDUP_WARNING, DupIndex
from .profiles import CONTENT_CATEGORIES, Profile, resolve_profile
from .receipts import RANK, PreviousContext, ReceiptStore, change_notices
from .render import RenderedItem, one_line, render_item, render_package, short_token_label

_REPS = ("full", "condensed", "reference")
_MIN_TASK_CHARS = 3
_MAX_TASK_CHARS = 20_000
_REASON_TEXT = {
    "already_supplied": "already supplied earlier (unchanged)",
    "duplicate_of_delivered": "same content as an item supplied earlier",
    "exact_duplicate": "exact duplicate of an included item",
    "normalized_duplicate": "duplicate of an included prose item (only line endings/outer whitespace differ)",
    "per_source_limit": "per-source chunk limit reached",
    "low_relevance": "below the relevance floor for this profile",
    "budget": "did not fit the token budget",
    "category_max": "its category reached the configured hard maximum (tokens.category_max)",
    "required_over_budget": "required content alone exceeds the budget",
    "low_marginal_value": "compact strategy: adds little beyond what is already included",
    "source_changed": "its file changed or vanished on disk since indexing (re-index to include current content)",
}
_STRATEGIES = ("fill", "compact")
_TERM_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}|\d+(?:\.\d+)?")


def _terms(text: str) -> set[str]:
    return {t.lower() for t in _TERM_RE.findall(text)}
_DEDUP_REASONS = ("already_supplied", "duplicate_of_delivered", "exact_duplicate", "normalized_duplicate")

ContextProvider = Callable[[ProjectScope, "AssembleRequest", Profile], list[Candidate]]


@dataclass
class AssembleRequest:
    task: str
    role: str | None = None
    profile: str = "general"
    budget: int | None = None
    previous_context_ids: list[str] = field(default_factory=list)
    required_constraints: list[str] = field(default_factory=list)
    focus_query: str | None = None
    path_prefix: str | None = None
    include_repo_map: bool | None = None
    strategy: str | None = None  # "fill" | "compact"; None = assembly.strategy from config


class Slot:
    """A candidate plus its assembly state (category, adjusted score, chosen representation)."""

    def __init__(self, cand: Candidate, category: str, adj: float, wrap: bool, tokens: TokenCounter):
        self.cand = cand
        self.category = category
        self.adj = adj
        self.required = bool(cand.extra.get("required"))
        self.status = "new"  # new | updated | upgraded
        self.prev_rank = 0
        self.prev_hash: str | None = None
        self.similar_to: dict[str, Any] | None = None
        self.rep: str | None = None
        self.drop_reason: str | None = None
        self.drop_detail = ""
        self._wrap = wrap
        self._tokens = tokens
        self._text: dict[str, str] = {}
        self._cost: dict[str, int] = {}

    def text(self, rep: str) -> str:
        if rep not in self._text:
            self._text[rep] = render_item(self.cand, rep, status=self.status, adj=self.adj, wrap=self._wrap)
        return self._text[rep]

    def cost(self, rep: str) -> int:
        if rep not in self._cost:
            self._cost[rep] = self._tokens.count(self.text(rep)) + 2
        return self._cost[rep]

    @property
    def current_cost(self) -> int:
        return self.cost(self.rep) if self.rep else 0


@dataclass
class _State:
    placed: list[Slot] = field(default_factory=list)
    refs: int = 0

    def set_rep(self, slot: Slot, rep: str | None) -> None:
        if slot.rep == "reference":
            self.refs -= 1
        if slot.rep is None and rep is not None:
            self.placed.append(slot)
        elif slot.rep is not None and rep is None:
            self.placed.remove(slot)
        slot.rep = rep
        if rep == "reference":
            self.refs += 1

    def cost(self) -> int:
        return sum(s.current_cost for s in self.placed)

    def category_cost(self, category: str) -> int:
        return sum(s.current_cost for s in self.placed if s.category == category)


class _CompactGate:
    """Opt-in "compact" strategy: an optional item is placed only while it adds evidence the package lacks.

    Two stops, checked when an item is about to be placed: its adjusted score is far below the best optional item
    (relevant evidence is exhausted), or most of its terms are already in the delivered content (redundant).
    Decision/constraint memories, constraint-category items and generated overviews are never gated. Items the dedup
    step flagged as differing variants of each other (e.g. "100 requests" vs "1000 requests") are decided as a group:
    all versions are offered or none is, so the package never silently presents one version as the only one.
    """

    def __init__(self, slots: list[Slot], relative_floor: float, min_novelty: float):
        self.best = max((s.adj for s in slots if not s.required and not self.exempt(s)), default=0.0)
        self.relative_floor = relative_floor
        self.floor = relative_floor * self.best
        self.min_novelty = min_novelty
        self.covered: set[str] = set()
        self._by_id = {s.cand.item_id: s for s in slots}
        self._group_verdict: dict[str, tuple[bool, str, str]] = {}  # group root -> (admit, decided by, detail)

    @staticmethod
    def exempt(s: Slot) -> bool:
        return bool(s.cand.extra.get("no_condense") or s.cand.extra.get("generated")) or s.category == "constraints"

    def _root(self, s: Slot) -> str:
        cur, seen = s, set()
        while cur.similar_to and cur.similar_to.get("item_id") in self._by_id and cur.cand.item_id not in seen:
            seen.add(cur.cand.item_id)
            cur = self._by_id[cur.similar_to["item_id"]]
        return cur.cand.item_id

    def _judge(self, s: Slot) -> str:
        if s.adj < self.floor:
            return f"score {s.adj:.2f} < {self.relative_floor:.2f} x best optional score {self.best:.2f}"
        terms = _terms(s.cand.content)
        if terms:
            novelty = len(terms - self.covered) / len(terms)
            if novelty < self.min_novelty:
                return f"only {novelty:.0%} of its terms are new to the package (< {self.min_novelty:.0%})"
        return ""

    def admit(self, s: Slot) -> bool:
        if s.drop_reason == "low_marginal_value":
            return False
        if s.required or self.exempt(s):
            return True
        root = self._root(s)
        root_slot = self._by_id.get(root)
        if root_slot is not None and root_slot is not s and (root_slot.required or self.exempt(root_slot)):
            return True  # a differing variant of always-included content is shown next to it
        verdict = self._group_verdict.get(root)
        if verdict is None:
            detail = self._judge(s)
            verdict = (not detail, s.cand.item_id, detail)
            self._group_verdict[root] = verdict
        admit, decided_by, detail = verdict
        if not admit:
            s.drop_reason = "low_marginal_value"
            s.drop_detail = detail if decided_by == s.cand.item_id else (
                f"left out together with {decided_by}, a differing variant of the same text: {detail}")
        return admit

    def placed(self, s: Slot) -> None:
        if s.rep == "full":
            self.covered |= _terms(s.cand.content)
        elif s.rep == "condensed":
            self.covered |= _terms(s.text("condensed"))


@dataclass
class AssembleResult:
    package_id: str
    project_id: str
    profile: Profile
    status: str
    text: str
    placed: list[Slot]
    budget: dict[str, Any]
    omitted: list[dict[str, Any]]
    dedup: dict[str, Any]
    receipt: dict[str, Any]
    warnings: list[str]
    notes: list[str]
    candidates_considered: int
    retrieval_ms: float
    elapsed_ms: float
    created_at: float

    def sections(self) -> list[dict[str, Any]]:
        from .render import SECTION_ORDER, SECTION_TITLES

        out: list[dict[str, Any]] = []
        for cat in SECTION_ORDER:
            items = [slot_view(s) for s in self.placed if s.category == cat]
            if items:
                out.append({"category": cat, "title": SECTION_TITLES[cat], "items": items})
        return out


def slot_view(s: Slot) -> dict[str, Any]:
    c = s.cand
    d: dict[str, Any] = {
        "item_id": c.item_id,
        "source_id": c.source_id,
        "kind": c.kind,
        "category": s.category,
        "location": c.location,
        "representation": s.rep,
        "status": s.status,
        "relevance_score": round(s.adj, 3),
        "retrieval_reason": "; ".join(c.reasons),
        "token_estimate": s.current_cost,
        "content_hash": c.content_hash,
        "last_modified": iso(c.last_modified),
    }
    if s.rep != "reference":
        d["content"] = s.text(s.rep or "full")
    if s.status == "updated" and s.prev_hash:
        d["previous_hash"] = s.prev_hash[:12]
    if s.similar_to:
        d["similar_to"] = s.similar_to
    return d


def _item_type(c: Candidate) -> str:
    if c.extra.get("generated"):
        return "generated"
    return "memory" if c.kind == "memory" else "chunk"


class AssemblyEngine:
    def __init__(
        self,
        settings: Settings,
        retrieval: RetrievalEngine,
        tokens: TokenCounter,
        receipts: ReceiptStore,
        intel: CodeIntel,
    ):
        self.settings = settings
        self.retrieval = retrieval
        self.tokens = tokens
        self.receipts = receipts
        self.intel = intel
        self.providers: list[ContextProvider] = []
        self.memory: Any = None  # MemoryEngine, wired by Services; used for conflict warnings
        # (scope, paths) -> {path: fresh|stale|missing}, wired by Services; used when assembly.verify_sources is on
        self.source_check: Callable[[ProjectScope, list[str]], dict[str, str]] | None = None

    def add_provider(self, provider: ContextProvider) -> None:
        self.providers.append(provider)

    @property
    def has_memory(self) -> bool:
        return any(getattr(s, "name", "") == "memory" for s in self.retrieval.sources)

    # ------------------------------------------------------------------ retrieval
    @staticmethod
    def categorize(c: Candidate) -> str:
        hinted = c.extra.get("category")
        if hinted in CONTENT_CATEGORIES:
            return str(hinted)
        if c.kind in ("code", "config"):
            return "code"
        if c.kind == "memory":
            mk = c.extra.get("memory_kind")
            level = c.extra.get("level")
            if mk in ("decision", "constraint"):
                return "constraints"
            if level == 2:
                return "historical"
            if level == 0:
                return "task_instructions"
            return "project_knowledge"
        return "project_knowledge"

    def _gather(self, scope: ProjectScope, req: AssembleRequest, profile: Profile, query: str, budget: int,
                warnings: list[str]) -> tuple[list[Candidate], int, float]:
        cfg = self.settings.assembly
        pool = cfg.pool_size
        buckets: list[tuple[set[str], int]] = [({"code", "config"}, pool), ({"doc"}, max(4, pool // 2))]
        if self.has_memory:
            buckets.append(({"memory"}, pool))
        cands: list[Candidate] = []
        considered = 0
        ms = 0.0
        for kinds, limit in buckets:
            resp = self.retrieval.search(
                scope, query, limit=limit, filters=Filters(path_prefix=req.path_prefix, kinds=kinds), mode="hybrid",
                weights=profile.weights or None,
            )
            cands.extend(resp.items)
            considered += resp.candidates_considered
            ms += resp.latency_ms
            warnings.extend(w for w in resp.warnings if w not in warnings)
        for provider in self.providers:
            cands.extend(provider(scope, req, profile))
        want_map = profile.include_repo_map if req.include_repo_map is None else req.include_repo_map
        if want_map:
            cand = self._repo_map_candidate(scope, req, budget)
            if cand is not None:
                cands.append(cand)
        return cands, considered, ms

    def _repo_map_candidate(self, scope: ProjectScope, req: AssembleRequest, budget: int) -> Candidate | None:
        data = self.intel.repository_map(scope, max_tokens=max(200, min(1500, int(budget * 0.12))),
                                         path_prefix=req.path_prefix, changed_paths=None)
        text = data.get("map") or ""
        if not text or not data.get("files_shown"):
            return None
        return Candidate(
            item_id="repomap", kind="map", source_id="generated:repo-map", content=text,
            token_count=int(data.get("token_estimate") or self.tokens.count(text)), content_hash=sha256_text(text),
            title="Repository map", score=0.55, reasons=["repository overview requested by the profile"],
            extra={"generated": True, "category": "project_knowledge", "prewrapped": True},
        )

    @staticmethod
    def _adjust(c: Candidate, profile: Profile) -> float:
        boost = profile.kind_boost.get(c.kind, 1.0)
        if c.path and is_test_path(c.path):
            boost *= profile.test_boost
        return c.score * boost

    # ------------------------------------------------------------------ dedup / filtering
    def _verify_sources(
        self, scope: ProjectScope, slots: list[Slot], warnings: list[str], notes: list[str]
    ) -> tuple[list[Slot], list[Slot], dict[str, Any]]:
        """assembly.verify_sources: re-hash the file behind every indexed candidate; an item whose file changed or
        vanished since indexing is left out with reason 'source_changed' (never silently, never a required item)."""
        files = sorted({s.cand.path for s in slots if s.cand.path and _item_type(s.cand) == "chunk"})
        info: dict[str, Any] = {"verified": False, "files_checked": 0, "changed_files": [], "ms": 0.0}
        if not files:
            return slots, [], info
        if not self.settings.assembly.verify_sources or self.source_check is None:
            notes.append("indexed file content was not re-verified against disk (assembly.verify_sources is off); "
                         "it reflects the last index run and may be outdated")
            return slots, [], info
        t0 = now()
        bad = {p: st for p, st in self.source_check(scope, files).items() if st != "fresh"}
        info.update(verified=True, files_checked=len(files), changed_files=sorted(bad), ms=round((now() - t0) * 1000, 2))
        keep: list[Slot] = []
        out: list[Slot] = []
        for s in slots:
            st = bad.get(s.cand.path or "") if _item_type(s.cand) == "chunk" else None
            if st is None:
                keep.append(s)
            elif s.required:
                keep.append(s)
                warnings.append(f"required item {s.cand.item_id} comes from {s.cand.path}, which is {st} on disk since indexing")
            else:
                s.drop_reason, s.drop_detail = "source_changed", f"{s.cand.path} is {st} on disk since indexing"
                out.append(s)
        if out:
            warnings.append(
                f"{len(out)} indexed item(s) were left out because their file changed or vanished since indexing "
                f"(reason 'source_changed' in omitted): {', '.join(sorted(bad))}; re-index to include current content"
            )
        return keep, out, info

    def _filter(
        self, slots: list[Slot], previous: PreviousContext, min_relevance: float
    ) -> tuple[list[Slot], list[Slot]]:
        cfg = self.settings.assembly
        idx = DupIndex(experimental_brace_dedup=cfg.experimental_brace_dedup)
        prev_hashes = {p.hash for p in previous.items.values() if p.rank >= RANK["full"] and not p.prefix}
        per_source: Counter[str] = Counter()
        kept: list[Slot] = []
        dropped: list[Slot] = []

        def drop(s: Slot, reason: str, detail: str = "") -> None:
            s.drop_reason, s.drop_detail = reason, detail
            dropped.append(s)

        for s in sorted(slots, key=lambda x: (-x.adj, x.cand.path or "", x.cand.start_line or 0, x.cand.item_id)):
            c = s.cand
            if not s.required and s.adj < min_relevance:
                drop(s, "low_relevance", f"score {s.adj:.2f} < {min_relevance:.2f}")
                continue
            prev = previous.items.get(c.item_id)
            if prev is not None:
                if prev.same_content(c.content_hash, c.extra.get("state_hash")):
                    s.prev_rank = prev.rank
                    if prev.rank >= RANK["full"]:
                        drop(s, "already_supplied", f"delivered in {prev.package_id or 'a previous context'}")
                        continue
                else:
                    s.status, s.prev_hash = "updated", prev.hash
            elif c.content_hash in prev_hashes:
                drop(s, "duplicate_of_delivered", "identical content was supplied under another id")
                continue
            verdict = idx.check(c.item_id, c.content, c.content_hash, c.language)
            if verdict is not None:
                if verdict.drop:
                    drop(s, verdict.kind, f"of {verdict.of} (similarity {verdict.similarity})")
                    continue
                s.similar_to = {"item_id": verdict.of, "similarity": verdict.similarity,
                                "differs_in": verdict.differs_in,
                                "note": "kept: similar text is not provably equivalent"}
            if not s.required and per_source[c.source_id] >= cfg.max_chunks_per_source:
                drop(s, "per_source_limit", f"{cfg.max_chunks_per_source} chunks already included from {c.source_id}")
                continue
            idx.add(c.item_id, c.content, c.content_hash, c.language)
            per_source[c.source_id] += 1
            kept.append(s)
        return kept, dropped

    # ------------------------------------------------------------------ budget placement
    def _try_place(self, slot: Slot, room: int, state: _State) -> bool:
        for rep in _REPS:
            if RANK[rep] <= slot.prev_rank:
                continue
            if rep == "condensed" and slot.cand.extra.get("no_condense"):
                continue
            if rep == "reference" and state.refs >= self.settings.assembly.max_references:
                continue
            if slot.cost(rep) <= room:
                state.set_rep(slot, rep)
                return True
        return False

    def _downgrade(self, slot: Slot, state: _State) -> int:
        cur = slot.rep or "reference"
        before = slot.current_cost
        for nxt in _REPS[_REPS.index(cur) + 1:]:
            if RANK[nxt] <= slot.prev_rank:
                continue
            if nxt == "condensed" and slot.cand.extra.get("no_condense"):
                continue
            if nxt == "reference" and state.refs >= self.settings.assembly.max_references:
                continue
            state.set_rep(slot, nxt)
            return before - slot.current_cost
        state.set_rep(slot, None)
        slot.drop_reason, slot.drop_detail = "budget", "removed to keep the rendered package within the token budget"
        return before

    def _omit_lines(self, slots: list[Slot], state: _State, dropped: list[Slot], level: int = 0) -> list[str]:
        """Describe what was left out; level 0 is most detailed, 3 a single summary line."""
        counts: Counter[str] = Counter()
        for s in [*dropped, *(x for x in slots if x.rep is None)]:
            counts[s.drop_reason or "budget"] += 1
        if level >= 3:
            n = sum(counts.values())
            return [f"{n} item(s) not included (see omitted list in the tool result)"] if n else []
        lines = [f"{n} item(s): {_REASON_TEXT.get(r, r)}" for r, n in counts.most_common()]
        if level >= 2:
            return lines
        budget_slots = sorted((s for s in slots if s.rep is None and (s.drop_reason or "budget") == "budget"),
                              key=lambda s: -s.adj)[:4 if level == 0 else 2]
        for s in budget_slots:
            lines.append(f"{one_line(s.cand.location, 80)} (~{s.cand.token_count} tokens) not included; "
                         f"fetch via context_retrieve item_ids=[\"{s.cand.item_id}\"]")
        return lines

    # ------------------------------------------------------------------ main entry
    def assemble(self, scope: ProjectScope, req: AssembleRequest) -> AssembleResult:
        cfg = self.settings.assembly
        task = (req.task or "").strip()
        if len(task) < _MIN_TASK_CHARS:
            raise InvalidInput("task must describe the work in at least a few words")
        if len(task) > _MAX_TASK_CHARS:
            raise InvalidInput(f"task is limited to {_MAX_TASK_CHARS} characters; put long material in project sources")
        budget = req.budget or self.settings.tokens.default_budget
        if budget < 200 or budget > self.settings.tokens.max_budget:
            raise InvalidInput(f"budget must be between 200 and {self.settings.tokens.max_budget} tokens")
        constraints = [c.strip() for c in req.required_constraints if c and c.strip()]
        profile = resolve_profile(req.profile, self.settings)
        strategy = req.strategy or cfg.strategy
        if strategy not in _STRATEGIES:
            raise InvalidInput(f"strategy must be one of {', '.join(_STRATEGIES)}")
        wrap = self.settings.security.wrap_untrusted
        t_start = now()
        warnings: list[str] = []
        if cfg.experimental_brace_dedup:
            warnings.append(EXPERIMENTAL_BRACE_DEDUP_WARNING)
        notes: list[str] = []
        package_id = new_id("pkg")
        headroom = int(budget * profile.fraction("headroom"))
        usable = budget - headroom
        previous = self.receipts.resolve_previous(scope, req.previous_context_ids)
        warnings.extend(previous.warnings)
        mem_changes = self.receipts.memory_changes(scope, previous)

        query = (req.focus_query or task)[:2000]
        cands, considered, retrieval_ms = self._gather(scope, req, profile, query, budget, warnings)
        uniq: dict[str, Candidate] = {}
        for c in cands:  # a provider and the search can return the same item: keep the better-scored one
            cur = uniq.get(c.item_id)
            if cur is None:
                uniq[c.item_id] = c
                continue
            keep, other = (c, cur) if c.score > cur.score else (cur, c)
            for flag in ("required", "no_condense"):  # whichever copy wins must keep both copies' safety markers
                if other.extra.get(flag):
                    keep.extra[flag] = True
            if "state_hash" not in keep.extra and "state_hash" in other.extra:
                keep.extra["state_hash"] = other.extra["state_hash"]
            uniq[c.item_id] = keep
        slots = [Slot(c, self.categorize(c), self._adjust(c, profile), wrap, self.tokens) for c in uniq.values()]
        slots, stale, verification = self._verify_sources(scope, slots, warnings, notes)
        kept, dropped = self._filter(slots, previous, cfg.min_relevance)
        dropped.extend(stale)

        # fixed content: task objective and coordinator-supplied constraints are never truncated or deduplicated
        task_text = f"## TASK OBJECTIVE\n{task}" + (f"\nRole: {one_line(req.role, 80)}" if req.role else "")
        constraints_text = "\n".join(f"- {c}" for c in constraints)
        task_cost = self.tokens.count(task_text)
        constraint_cost = self.tokens.count(constraints_text) + (14 if constraints else 0)

        state = _State()
        created_at = now()
        label = short_token_label(self.tokens.label)

        def render(items: list[Slot], omitted_lines: list[str]) -> str:
            ordered = sorted(items, key=lambda s: -s.adj)
            return render_package(
                package_id=package_id, project_id=scope.project_id, profile=profile.name, role=req.role, task=task,
                required_constraints=constraints,
                items=[RenderedItem(s.category, s.rep or "reference", s.text(s.rep or "reference")) for s in ordered],
                omitted_lines=omitted_lines, created_at=created_at, token_label=label, wrap=wrap,
                notices=change_notices(mem_changes, {s.cand.item_id for s in items if s.rep in ("full", "condensed")}),
            )

        base_tokens = self.tokens.count(render([], [])) + 60  # + section headers / "not included" block
        required = [s for s in kept if s.required]
        optional = [s for s in kept if not s.required]
        for s in sorted(required, key=lambda x: -x.adj):
            state.set_rep(s, "full")  # required memory content is delivered whole, whatever the category cap says
        required_total = base_tokens + state.cost()
        over_budget = required_total > usable
        gate = _CompactGate(kept, cfg.compact_relative_floor, cfg.compact_min_novelty) if strategy == "compact" else None
        if gate:
            for s in required:
                gate.placed(s)

        caps = {c: int(profile.fraction(c) * budget) for c in CONTENT_CATEGORIES}
        caps["task_instructions"] = max(0, caps["task_instructions"] - task_cost)
        caps["constraints"] = max(0, caps["constraints"] - constraint_cost)
        for cat in ("task_instructions", "constraints"):
            caps[cat] = max(0, caps[cat] - state.category_cost(cat))
        avail = max(0, usable - base_tokens - state.cost())
        cap_sum = sum(caps.values())
        if cap_sum > avail > 0:
            caps = {c: int(v * avail / cap_sum) for c, v in caps.items()}  # fixed content ate into the allocations
        elif avail <= 0:
            caps = {c: 0 for c in caps}
        hard_max = self.settings.tokens.category_max
        fixed_cost = {"task_instructions": task_cost, "constraints": constraint_cost}

        def within_max(cat: str, room: int) -> int:
            """Room an optional item may use in `cat`: the soft room, never past the category's hard maximum."""
            if cat not in hard_max:
                return room
            return min(room, max(0, hard_max[cat] - fixed_cost.get(cat, 0) - state.category_cost(cat)))

        if over_budget:
            for s in optional:
                s.drop_reason, s.drop_detail = "required_over_budget", "required content exceeds the budget"
            warnings.append(
                f"required content (~{required_total} tokens incl. package overhead) exceeds the usable budget "
                f"({usable}); no optional context was included. Raise the budget or shorten the required constraints."
            )
        else:
            order = sorted((c for c in CONTENT_CATEGORIES), key=lambda c: -profile.fraction(c))
            order = ["constraints", "task_instructions", *[c for c in order if c not in ("constraints", "task_instructions")]]
            for cat in order:
                room = caps[cat]
                for s in sorted((x for x in optional if x.category == cat), key=lambda x: -x.adj):
                    if gate and not gate.admit(s):
                        continue
                    if self._try_place(s, within_max(cat, room), state):
                        room -= s.current_cost
                        if gate:
                            gate.placed(s)
            # rollover: budget left by sparse categories goes to the best remaining items, then upgrades
            for s in sorted(optional, key=lambda x: -x.adj):
                leftover = int((usable - base_tokens - state.cost() - task_cost - constraint_cost) * 0.98)
                if leftover <= 0:
                    break
                room = within_max(s.category, leftover)
                if s.rep is None:
                    if gate and not gate.admit(s):
                        continue
                    if self._try_place(s, room, state):
                        if gate:
                            gate.placed(s)
                    elif room < leftover and self._try_place(s, leftover, state):  # only the hard maximum stops it
                        state.set_rep(s, None)
                        s.drop_reason = "category_max"
                        s.drop_detail = f"{s.category} maximum is {hard_max[s.category]} tokens"
                elif s.rep != "full":
                    for rep in _REPS[: _REPS.index(s.rep)]:
                        if rep == "condensed" and s.cand.extra.get("no_condense"):
                            continue
                        if RANK[rep] > s.prev_rank and s.cost(rep) - s.current_cost <= room:
                            state.set_rep(s, rep)
                            if gate:
                                gate.placed(s)
                            break

        # enforce the budget on the rendered text (token counts are not exactly additive)
        text = render(state.placed, [])
        total = self.tokens.count(text)
        guard = 0
        while total > usable and guard < 400:
            victims = sorted((s for s in state.placed if not s.required), key=lambda s: s.adj)
            if not victims:
                break
            saved, excess = 0, total - usable + 8
            for v in victims:
                saved += self._downgrade(v, state)
                if saved >= excess:
                    break
            text = render(state.placed, [])
            total = self.tokens.count(text)
            guard += 1
        omit_slots = [s for s in kept if s.rep is None]
        for s in omit_slots:
            if s.drop_reason is None:
                s.drop_reason, s.drop_detail = "budget", f"needs ~{s.cost('full')} tokens (full) / {s.cost('condensed')} (condensed)"

        def with_omissions() -> tuple[str, int, list[str]]:
            """The 'not included' block costs tokens too: use the most detailed variant that still fits."""
            out: tuple[str, int, list[str]] = ("", 0, [])
            for level in range(4):
                lines = self._omit_lines(kept, state, dropped, level)
                t = render(state.placed, lines)
                out = (t, self.tokens.count(t), lines)
                if out[1] <= usable:
                    break
            return out

        text, total, omitted_lines = with_omissions()
        while total > usable and any(not s.required for s in state.placed):
            self._downgrade(min((s for s in state.placed if not s.required), key=lambda s: s.adj), state)
            text, total, omitted_lines = with_omissions()
        status = "ok" if total <= usable else "over_budget"
        final_notices = change_notices(mem_changes, {s.cand.item_id for s in state.placed if s.rep in ("full", "condensed")})
        warnings.extend(final_notices)
        if status == "over_budget" and not over_budget:
            warnings.append(f"package is ~{total} tokens, above the usable budget {usable}; required content could not be reduced")
        if total > budget:
            warnings.append(f"package (~{total}) exceeds even the total budget ({budget}); required content is never truncated")

        # ---- reporting
        all_omitted = [*dropped, *[s for s in kept if s.rep is None]]
        omitted = [
            {"item_id": s.cand.item_id, "source_id": s.cand.source_id, "location": s.cand.location, "category": s.category,
             "reason": s.drop_reason or "budget", "explanation": _REASON_TEXT.get(s.drop_reason or "budget", ""),
             "detail": s.drop_detail, "tokens_if_included": s.cand.token_count, "relevance_score": round(s.adj, 3)}
            for s in sorted(all_omitted, key=lambda x: -x.adj)
        ]
        dedup_counts = Counter(o["reason"] for o in omitted if o["reason"] in _DEDUP_REASONS)
        dedup = {
            "removed": sum(dedup_counts.values()),
            "by_reason": dict(dedup_counts),
            "tokens_avoided": sum(o["tokens_if_included"] for o in omitted if o["reason"] in _DEDUP_REASONS),
            "similar_but_kept": [
                {"item_id": s.cand.item_id, **(s.similar_to or {})} for s in state.placed if s.similar_to
            ],
            "previous_ids_resolved": len(previous.items),
            "previous_packages": previous.packages,
        }
        cat_report = {}
        for cat in CONTENT_CATEGORIES:
            used = state.category_cost(cat) + (task_cost if cat == "task_instructions" else 0) + (
                constraint_cost if cat == "constraints" else 0)
            cat_report[cat] = {
                "allocated": int(profile.fraction(cat) * budget), "used": used,
                "items": sum(1 for s in state.placed if s.category == cat),
            }
            if cat in hard_max:
                cat_report[cat]["max"] = hard_max[cat]
                if used > hard_max[cat]:
                    cat_report[cat]["over_max_by"] = used - hard_max[cat]
                    warnings.append(f"required content in {cat} (~{used} tokens) exceeds its configured maximum "
                                    f"({hard_max[cat]}); required items, the task and required constraints are never dropped")
        budget_report = {
            "requested": budget, "usable": usable, "headroom": headroom, "used": total,
            "utilization": round(total / usable, 3) if usable else 0.0,
            "within_budget": total <= usable, "over_by": max(0, total - usable),
            "token_method": self.tokens.label, "categories": cat_report, "strategy": strategy,
        }
        gated = sum(1 for s in kept if s.rep is None and s.drop_reason == "low_marginal_value")
        if gated:
            notes.append(f"compact strategy left out {gated} item(s) that added little beyond the included content "
                         "(reason 'low_marginal_value' in omitted); use strategy='fill' to spend the whole budget")
        if not self.has_memory:
            notes.append("no memory source registered; package contains indexed project sources only")
        else:
            mem_slots = [s for s in state.placed if s.cand.kind == "memory"]
            if self.memory is not None and len(mem_slots) > 1:
                for cf in self.memory.open_conflicts_among(scope, [s.cand.item_id for s in mem_slots]):
                    warnings.append(
                        f"CONFLICT between included memories {cf['memory_a']} and {cf['memory_b']}: {cf['reason']}. "
                        "Both are shown; ask the coordinator/user which applies before acting on either."
                    )
            lost = [s for s in kept if s.cand.extra.get("no_condense") and (s.rep is None or s.rep == "reference")]
            if lost:
                warnings.append(
                    f"{len(lost)} decision/constraint/protected memory(ies) could not be included in full within the budget "
                    f"({', '.join(s.cand.item_id for s in lost[:5])}); raise the budget or fetch them with memory_get, or memory_search with stage='chunk'"
                )
        if not state.placed:
            if final_notices:
                notes.append("no new context items; the package carries changes to earlier deliveries that must be applied")
            elif dedup["removed"]:
                notes.append("everything relevant was already supplied (see 'deduplicated'); nothing new to send")
            else:
                status = "empty" if status == "ok" else status
                if any(s.drop_reason in ("budget", "required_over_budget") for s in kept):
                    notes.append("the budget is too small to include any context beyond the task and constraints; raise the budget")
                else:
                    notes.append("no relevant indexed context found for this task; the package holds the task and constraints only")
        content_hashes = {s.cand.item_id: s.cand.content_hash[:12] for s in state.placed}
        receipt = {
            "package_id": package_id,
            "project_id": scope.project_id,
            "retrieved_at": iso(created_at),
            "memory_ids": [s.cand.item_id for s in state.placed if s.cand.kind == "memory"],
            "source_ids": sorted({s.cand.source_id for s in state.placed}),
            "item_ids": [s.cand.item_id for s in state.placed],
            "content_hashes": content_hashes,
            "token_estimates": {**{s.cand.item_id: s.current_cost for s in state.placed}, "_package_total": total},
            "token_method": self.tokens.label,
        }

        rows: list[dict[str, Any]] = [
            {"item_id": "task", "item_type": "task", "source_id": "coordinator", "kind": "task",
             "category": "task_instructions", "representation": "full", "status": "new",
             "content_hash": sha256_text(task), "location": "task objective", "tokens": task_cost, "score": None,
             "reason": "supplied by the coordinator", "last_modified": None}
        ]
        for c in constraints:
            rows.append({
                "item_id": f"req_{sha256_text(c)[:10]}", "item_type": "constraint", "source_id": "coordinator",
                "kind": "constraint", "category": "constraints", "representation": "full", "status": "new",
                "content_hash": sha256_text(c), "location": "required constraint", "tokens": self.tokens.count(c),
                "score": None, "reason": "required by the coordinator", "last_modified": None,
            })
        for s in state.placed:
            c = s.cand
            rows.append({
                "item_id": c.item_id, "item_type": _item_type(c), "source_id": c.source_id, "kind": c.kind,
                "category": s.category, "representation": s.rep, "status": s.status, "content_hash": c.content_hash,
                "location": c.location, "tokens": s.current_cost, "score": round(s.adj, 4),
                "reason": "; ".join(c.reasons)[:300], "last_modified": c.last_modified,
                "state_hash": c.extra.get("state_hash"),
            })
        explain = {
            "query": query,
            "profile": {"name": profile.name, "description": profile.description,
                        "allocation": {k: round(v, 3) for k, v in profile.allocation.items()},
                        "weights": profile.weights, "kind_boost": profile.kind_boost, "test_boost": profile.test_boost},
            "budget": budget_report,
            "items": [slot_view(s) | {"content": None} for s in state.placed],
            "omitted": omitted[:200],
            "dedup": dedup,
            "warnings": warnings,
            "notes": notes,
            "retrieval": {"candidates_considered": considered, "latency_ms": round(retrieval_ms, 2)},
            "source_verification": verification,
        }
        receipt_warning = self.receipts.save(
            scope, package_id=package_id, task=task, role=req.role, profile=profile.name, budget=budget,
            package_tokens=total, token_method=self.tokens.method, previous_ids=req.previous_context_ids,
            explain=explain, items=rows, created_at=created_at, query=query,
        )
        if receipt_warning:
            warnings.append(receipt_warning)
        return AssembleResult(
            package_id=package_id, project_id=scope.project_id, profile=profile, status=status, text=text,
            placed=sorted(state.placed, key=lambda s: -s.adj), budget=budget_report, omitted=omitted, dedup=dedup,
            receipt=receipt, warnings=warnings, notes=notes, candidates_considered=considered,
            retrieval_ms=retrieval_ms, elapsed_ms=round((now() - t_start) * 1000, 2), created_at=created_at,
        )
