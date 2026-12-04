from __future__ import annotations

from pathlib import Path

import pytest
from mcp import Client

from context_gateway.assembly.engine import AssembleRequest
from context_gateway.errors import (
    AccessDenied,
    ConflictDetected,
    InvalidInput,
    NotFound,
    ProtectedMemory,
    SecretRejected,
    VersionConflict,
)
from context_gateway.retrieval.types import Filters
from context_gateway.server.app import build_server
from context_gateway.services import Services

from .conftest import make_repo, make_settings

AWS = "AKIAIOSFODNN7EXAMPLE"


def mem_search(svc: Services, pid: str, query: str, **kw):
    return svc.search(pid, query, filters=Filters(kinds={"memory"}, **kw))


def ids(resp) -> list[str]:
    return [c.item_id for c in resp.items]


@pytest.fixture
def scope(svc: Services, project: str):
    return svc.scope(project)


# ------------------------------------------------------------------------------------------ scenario 6
def test_scenario_06_create_and_retrieve_persistent_memories(svc: Services, project: str, scope):
    a = svc.memory.create(scope, title="Session signing", content="Sessions are signed with HMAC-SHA256 and expire after 30 minutes.",
                          level=1, kind="architecture", tags=["auth", "sessions"], author="agent-1")["memory"]
    b = svc.memory.create(scope, title="Retry lesson", content="Payment retries need exponential backoff; fixed delays caused thundering herds.",
                          level=2, kind="lesson", epistemic_status="verified")["memory"]
    assert a["memory_id"].startswith("mem_") and a["version"] == 1 and a["status"] == "active"
    assert a["protected"] is True and b["protected"] is False  # architecture is protected by default, lessons are not

    got = svc.memory.get(scope, a["memory_id"])
    assert got["content"].startswith("Sessions are signed") and got["tags"] == ["auth", "sessions"]

    hits = mem_search(svc, project, "how are sessions signed")
    assert ids(hits)[0] == a["memory_id"]
    top = hits.items[0]
    assert top.kind == "memory" and top.extra["level"] == 1 and top.extra["memory_kind"] == "architecture"
    assert "L1 architecture" in " ".join(top.reasons)

    assert ids(mem_search(svc, project, "exponential backoff", levels=[2])) == [b["memory_id"]]
    assert mem_search(svc, project, "exponential backoff", levels=[1]).items == []
    assert ids(mem_search(svc, project, "sessions", tags=["auth"])) == [a["memory_id"]]
    assert mem_search(svc, project, "sessions", memory_kinds=["lesson"]).items == []
    # memories never appear in ordinary code/doc searches
    assert all(c.kind != "memory" for c in svc.search(project, "sessions signed HMAC").items)


def test_exact_duplicate_returns_existing_memory(svc: Services, scope):
    one = svc.memory.create(scope, title="Cache policy", content="Cache entries live for five minutes.")
    two = svc.memory.create(scope, title="Cache policy", content="Cache entries live for five minutes.")
    assert two["deduplicated"] is True and two["memory"]["memory_id"] == one["memory"]["memory_id"]
    assert svc.memory.counts(scope)["active"] == 1
    three = svc.memory.create(scope, title="Cache policy", content="Cache entries live for five minutes.", dedupe=False)
    assert three["created"] and svc.memory.counts(scope)["active"] == 2


def test_validation_errors(svc: Services, scope):
    with pytest.raises(InvalidInput):
        svc.memory.create(scope, title="x", content="y", kind="nonsense")
    with pytest.raises(InvalidInput):
        svc.memory.create(scope, title="x", content="y", level=7)
    with pytest.raises(InvalidInput):
        svc.memory.create(scope, title="", content="y")
    with pytest.raises(InvalidInput):
        svc.memory.create(scope, title="x", content="  ")
    with pytest.raises(NotFound):
        svc.memory.get(scope, "mem_missing")


def test_opposing_decision_operators_do_not_share_a_memory(svc: Services, scope):
    def store(rule):
        return svc.memory.create(scope, title="Queue admission", kind="decision", content=rule)

    lower = store("Accept when delay < 3.")
    upper = store("Accept when delay > 3.")
    assert upper["created"] and lower["memory"]["memory_id"] != upper["memory"]["memory_id"]
    assert len(upper["conflicts"]) == 1 and "bound" in upper["conflicts"][0]["reason"]
    assert store("Accept when delay > 3.  \r\n")["memory"]["memory_id"] == upper["memory"]["memory_id"]
    assert not store("Accept when priority > 3.")["conflicts"]
    assert not store("Accept when weight <= 3.")["conflicts"]
    assert not store("Accept when weight >= 3.")["conflicts"]  # these rules intersect at 3


def test_formatting_variants_of_one_value_are_not_conflicts_but_real_changes_are():
    from context_gateway.memory.conflicts import compare

    def flagged(a, b):
        return bool(compare("Limit", a, "Limit", b)[2])

    same = [
        ("Responses are capped at 1,000 items.", "Responses are capped at 1000 items."),
        ("Calls time out after 5 seconds.", "Calls time out after 5000 ms."),
        ("Calls time out after five seconds.", "Calls time out after 5 s."),
        ("Uploads are limited to 2 MB.", "Uploads are limited to 2048 KB."),
        ("The service requires Python 3.12.", "The service requires Python 3.12.1."),
        ("Accept users when age >= 18.", "Accept users when age > 17."),
        ("Accept users when age is at least 18.", "Accept users when age >= 18."),
        ("Indent with four spaces.", "Indent with 4 spaces."),
        ("Do not use Redis for caching.", "Don't use Redis for caching."),
    ]
    different = [
        ("Calls time out after 5 seconds.", "Calls time out after 5 minutes."),
        ("Uploads are limited to 2 MB.", "Uploads are limited to 3 MB."),
        ("The service requires Python 3.1.", "The service requires Python 3.10."),
        ("The service requires Python 3.12.1.", "The service requires Python 3.12.2."),
        ("Accept users when age >= 18.", "Accept users when age >= 21."),
        ("Indent with two spaces.", "Indent with four spaces."),
        ("Retries are allowed for idempotent calls.", "Retries aren't allowed for idempotent calls."),
    ]
    assert [p for p in same if flagged(*p)] == []
    assert [p for p in different if not flagged(*p)] == []


def test_negation_only_counts_when_it_restates_the_other_statement():
    from context_gateway.memory.conflicts import compare

    base = "Use PostgreSQL for persistence."
    assert not compare("Persistence", f"{base} Do not store secrets in the database.", "Persistence", base)[2]
    assert not compare("Cache", "Use Redis as the cache layer.", "Cache", "Use Redis as the cache layer, but do not cache user profiles.")[2]
    assert compare("Cache", "Use Redis as the cache layer.", "Cache", "Do not use Redis as the cache layer.")[2]


def test_conflict_fixture_precision_recall_floor():
    """benchmarks/conflict_pairs.json holds hand-labelled pairs; the fixed rules must keep these floors."""
    import json

    from context_gateway.memory.conflicts import compare

    pairs = json.loads((Path(__file__).resolve().parent.parent / "benchmarks" / "conflict_pairs.json").read_text(encoding="utf-8"))["pairs"]
    benign_blocking, missed_explicit = [], []  # benign_blocking: benign pairs flagged outside the known scope residue
    for p in pairs:
        signals = compare(*p["a"], *p["b"])[2]
        if not p["conflict"] and signals and p["cat"] != "scope":  # different-scope pairs are a known residue (5 of 34 benign)
            benign_blocking.append(p["id"])
        if p["conflict"] and p["cat"] != "paraphrase" and not signals:
            missed_explicit.append(p["id"])
    assert benign_blocking == []
    assert set(missed_explicit) <= {"cho-7"}  # known: different title/wording leaves < 2 shared topic terms


def test_reject_mode_refuses_every_flagged_conflict_even_when_the_titles_differ(svc: Services, scope):
    """Differing title adjectives are not evidence of different scopes: reject must keep refusing both of these."""
    svc.memory.record_decision(scope, title="Reliable storage", decision="Use PostgreSQL for all application persistence.")
    with pytest.raises(ConflictDetected):
        svc.memory.record_decision(scope, title="Durable storage", decision="Use MySQL for all application persistence.",
                                   on_conflict="reject")
    svc.memory.record_decision(scope, title="Billing storage", decision="The billing service uses PostgreSQL for storage.")
    with pytest.raises(ConflictDetected):
        svc.memory.record_decision(scope, title="Reporting storage", decision="The reporting service uses MySQL for storage.",
                                   on_conflict="reject")
    svc.memory.record_decision(scope, title="Cache layer", decision="Use Redis as the cache layer.")
    with pytest.raises(ConflictDetected):
        svc.memory.record_decision(scope, title="Cache layer", decision="Do not use Redis as the cache layer.", on_conflict="reject")


def test_memory_dedupe_merges_only_certain_copies(svc: Services, scope):
    def store(content):
        return svc.memory.create(scope, title="Invoice export", content=content)

    first = store('Write the currency as "USD".\nRun:\n    export --fmt "a  b"')
    assert store('Write the currency as "USD".\r\nRun:\r\n    export --fmt "a  b"\r\n\r\n')["deduplicated"]
    distinct = [
        'Write the currency as "usd".\nRun:\n    export --fmt "a  b"',
        'Write the currency as "USD".\nRun:\n    export --fmt "a b"',
        'Write the currency as "USD".\nRun:\nexport --fmt "a  b"',
    ]
    made = [store(c) for c in distinct]
    assert all(m["created"] for m in made)
    assert len({first["memory"]["memory_id"], *(m["memory"]["memory_id"] for m in made)}) == 4


# ------------------------------------------------------------------------------------------ scenario 7
def test_scenario_07_restart_preserves_memories(tmp_path: Path, repo: Path):
    s1 = Services(make_settings(tmp_path), tmp_path)
    s1.projects.register(str(repo), project_id="proj-a")
    s1.index("proj-a")
    sc = s1.scope("proj-a")
    made = s1.memory.create(sc, title="Storage choice", content="We store session data in SQLite with WAL journaling.",
                            kind="decision", level=1, author="user")["memory"]
    s1.memory.update(sc, made["memory_id"], content="We store session data in SQLite with WAL journaling and nightly backups.",
                     change_reason="added backups")
    s1.memory.upsert_task(sc, title="Add backups", status="completed", summary="Nightly backup job added.")
    s1.close()

    s2 = Services(make_settings(tmp_path), tmp_path)  # new process state, same database file
    try:
        sc2 = s2.scope("proj-a")
        got = s2.memory.get(sc2, made["memory_id"], include_history=True)
        assert got["version"] == 2 and "nightly backups" in got["content"]
        assert [h["version"] for h in got["history"]] == [1, 2]
        assert ids(mem_search(s2, "proj-a", "SQLite WAL backups"))[0] == made["memory_id"]  # FTS + vectors survive too
        assert s2.memory.task_history(sc2)["tasks"][0]["title"] == "Add backups"
        assert s2.memory.counts(sc2)["active"] == 2  # the decision and the auto-created task history memory
    finally:
        s2.close()


# ------------------------------------------------------------------------------------------ versioning / protection
def test_update_versions_history_and_optimistic_concurrency(svc: Services, scope):
    m = svc.memory.create(scope, title="Build tool", content="Builds use make.", kind="convention")["memory"]
    ref = m["memory_id"]
    u = svc.memory.update(scope, ref, content="Builds use make and ninja.", metadata={"owner": "infra"}, expected_version=1)
    assert u["memory"]["version"] == 2 and u["memory"]["metadata"] == {"owner": "infra"}
    with pytest.raises(VersionConflict):
        svc.memory.update(scope, ref, content="stale write", expected_version=1)
    svc.memory.update(scope, ref, metadata={"owner": None})
    assert svc.memory.get(scope, ref)["metadata"] == {}
    old = svc.memory.get(scope, ref, version=1)
    assert old["content"] == "Builds use make." and old["viewing_version"] == 1
    # the search index follows the update
    assert ids(mem_search(svc, scope.project_id, "ninja")) == [ref]
    assert mem_search(svc, scope.project_id, "make ninja").items[0].content_hash == svc.memory.load_candidates(scope, [ref])[0].content_hash


@pytest.mark.parametrize("op", ["update", "archive"])
def test_concurrent_writers_with_same_expected_version_one_conflicts(svc: Services, scope, monkeypatch, op):
    import threading

    m = svc.memory.create(scope, title="Writer race", content="Initial text.", kind="note")["memory"]
    ref = m["memory_id"]
    barrier = threading.Barrier(2)
    real_row = svc.memory._row
    seen: set[int] = set()

    def row_then_wait(sc, r):
        row = real_row(sc, r)
        ident = threading.get_ident()
        if ident not in seen:  # both writers have read version 1 before either writes
            seen.add(ident)
            barrier.wait(timeout=10)
        return row

    monkeypatch.setattr(svc.memory, "_row", row_then_wait)
    results: list[object] = []

    def writer(i: int) -> None:
        try:
            if op == "update":
                results.append(svc.memory.update(scope, ref, content=f"Writer {i} text.", expected_version=1))
            else:
                results.append(svc.memory.archive(scope, ref, reason=f"writer {i}", expected_version=1))
        except Exception as exc:  # noqa: BLE001
            results.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    monkeypatch.undo()
    assert sorted(type(r).__name__ for r in results) == ["VersionConflict", "dict"]
    assert svc.memory.get(scope, ref)["version"] == 2


def test_protected_memories_need_a_reason_and_are_never_deleted(svc: Services, scope):
    ref = svc.memory.record_decision(scope, title="Use SQLite", decision="Use SQLite for storage.")["memory"]["memory_id"]
    with pytest.raises(ProtectedMemory):
        svc.memory.update(scope, ref, content="Use Postgres for storage.")
    with pytest.raises(ProtectedMemory):
        svc.memory.archive(scope, ref)
    svc.memory.update(scope, ref, tags=["storage"])  # non-substantive edits are fine
    svc.memory.archive(scope, ref, reason="obsolete after migration")
    assert svc.memory.get(scope, ref)["status"] == "archived"
    assert svc.memory.list(scope)["total"] == 0 and svc.memory.list(scope, status="archived")["total"] == 1
    svc.memory.archive(scope, ref, restore=True)
    assert svc.memory.get(scope, ref)["status"] == "active"


def test_archive_excludes_from_search_but_keeps_history(svc: Services, project: str, scope):
    ref = svc.memory.create(scope, title="Temp finding", content="The flaky test fails on Tuesdays.", level=2, kind="finding")["memory"]["memory_id"]
    assert ids(mem_search(svc, project, "flaky test"))
    svc.memory.archive(scope, ref, reason="fixed")
    assert mem_search(svc, project, "flaky test").items == []
    archived = mem_search(svc, project, "flaky test", include_archived=True)
    assert ids(archived) == [ref] and archived.items[0].extra["status"] == "archived"
    with pytest.raises(InvalidInput):
        svc.memory.update(scope, ref, content="edit while archived")


def test_links_and_supersede_relation(svc: Services, scope):
    a = svc.memory.create(scope, title="Old API", content="The public API is versioned in the URL path.", kind="interface")["memory"]["memory_id"]
    b = svc.memory.create(scope, title="Rate limit", content="API clients are limited to 100 requests per minute.", kind="constraint")["memory"]["memory_id"]
    svc.memory.link(scope, b, a, "depends_on", note="limit applies per API version")
    links = svc.memory.get(scope, a)["links"]
    assert svc.memory.get(scope, a)["links"]["incoming"][0]["memory_id"] == b
    svc.memory.link(scope, b, a, "depends_on", remove=True)
    assert svc.memory.get(scope, a)["links"]["incoming"] == []
    with pytest.raises(InvalidInput):
        svc.memory.link(scope, a, a, "related_to")
    with pytest.raises(InvalidInput):
        svc.memory.link(scope, a, b, "likes")
    with pytest.raises(NotFound):
        svc.memory.link(scope, a, "mem_nope", "related_to")


# ------------------------------------------------------------------------------------------ secrets
def test_secrets_are_redacted_by_default(svc: Services, scope):
    m = svc.memory.create(scope, title="Deploy notes", content=f"Use key {AWS} to deploy.", metadata={"note": f"also {AWS}"})
    text = svc.memory.get(scope, m["memory"]["memory_id"])
    assert AWS not in text["content"] and AWS not in str(text["metadata"]) and "REDACTED" in text["content"].upper()
    assert any("secret" in w.lower() for w in m["warnings"]) or text.get("secrets_redacted_or_present")


def test_secret_policy_reject(tmp_path: Path, repo: Path):
    s = Services(make_settings(tmp_path, security={"memory_secret_policy": "reject"}), tmp_path)
    try:
        s.projects.register(str(repo), project_id="p")
        sc = s.scope("p")
        with pytest.raises(SecretRejected):
            s.memory.create(sc, title="t", content=f"token {AWS}")
        assert s.memory.counts(sc)["active"] == 0
        with pytest.raises(SecretRejected):
            s.memory.upsert_task(sc, title="Rotate", summary=f"old key {AWS}")
        with pytest.raises(SecretRejected):  # a value under a credential-named key needs no recognizable format
            s.memory.create(sc, title="t", content="c", metadata={"password": "SyntheticPassword123"})
        assert s.memory.counts(sc)["active"] == 0
    finally:
        s.close()


def test_secret_policy_covers_every_persisted_field(svc: Services, project: str, scope):
    gh = "ghp_" + "Z" * 36  # synthetic token-shaped marker, not a credential
    pw = "SyntheticPassword123"
    m = svc.memory.create(
        scope, title="Deploy notes", content='Staging config: {"password": "SyntheticPassword123"}', tags=["ops", gh],
        source_type="doc", source_uri=f"https://example.invalid/{gh}", source_id=gh, author=f"bot {gh}",
        metadata={gh: "key holds a token", "password": pw, "nested": {"db_password": "hunter2!"}, "plain": "keep me"},
    )
    mid = m["memory"]["memory_id"]
    other = svc.memory.create(scope, title="Rollback notes", content="Roll back with the previous image tag.")["memory"]["memory_id"]
    svc.memory.link(scope, other, mid, "related_to", note=f"see {gh}")
    svc.memory.update(scope, mid, tags=["ops"], change_reason=f"rotated {gh}", changed_by=gh)
    svc.memory.archive(scope, other, reason=f"obsolete {gh}", by=gh)
    task = svc.memory.upsert_task(scope, title="Rotate", status="in_progress", files=[f"cfg/{gh}.env"], agent=gh, memory_ids=[mid])
    clean, found = svc.memory.sanitize_payload({gh: 1, "config": {"password": pw}, "note": f'{{"password": "{pw}"}}'})
    svc.projects.update_state(project, clean)

    tables = [r[0] for r in svc.db.query("SELECT name FROM sqlite_master WHERE type = 'table'")]
    dump = "\n".join(str(tuple(r)) for t in tables for r in svc.db.query(f'SELECT * FROM "{t}"')).lower()
    assert gh.lower() not in dump and pw.lower() not in dump and "hunter2!" not in dump
    got = svc.memory.get(scope, mid)
    assert got["metadata"]["plain"] == "keep me" and got["metadata"]["password"] == "[REDACTED:secret_field]"
    assert "[REDACTED:github_token]" in got["source_uri"] and got["author"] == "bot [REDACTED:github_token]"
    assert found == 3 and any("secret" in w for w in m["warnings"]) and any("secret" in w for w in task["warnings"])


# ------------------------------------------------------------------------------------------ scenario 11
def test_scenario_11_conflicting_architectural_decisions_are_detected(svc: Services, project: str, scope):
    first = svc.memory.record_decision(
        scope, title="Primary datastore", decision="We will use PostgreSQL as the primary datastore for sessions.",
        rationale="Mature and relational.",
    )
    assert first["conflicts"] == []
    a = first["memory"]["memory_id"]

    second = svc.memory.record_decision(
        scope, title="Datastore change", decision="We will not use PostgreSQL as the primary datastore; use SQLite for sessions instead.",
    )
    b = second["memory"]["memory_id"]
    assert len(second["conflicts"]) == 1 and {second["conflicts"][0]["memory_a"], second["conflicts"][0]["memory_b"]} == {a, b}
    assert any("conflict" in w.lower() for w in second["warnings"])
    # nothing is overwritten: both decisions are intact and active
    assert svc.memory.get(scope, a)["status"] == "active" and "PostgreSQL" in svc.memory.get(scope, a)["content"]
    assert svc.memory.get(scope, b)["status"] == "active"
    assert svc.memory.counts(scope)["open_conflicts"] == 1
    assert len(svc.memory.get(scope, a)["open_conflicts"]) == 1

    # assembly shows both and warns the coordinator instead of silently picking one
    res = svc.assemble(project, AssembleRequest(task="which datastore do we use for sessions", budget=3000))
    assert a in res.text and b in res.text
    assert any("CONFLICT" in w and a in w and b in w for w in res.warnings)

    # explicit resolution: keep one, the other is superseded (history preserved)
    cid = svc.memory.list_conflicts(scope)[0]["conflict_id"]
    out = svc.memory.resolve_conflict(scope, cid, action="resolve", resolution="SQLite chosen by the user", keep=b, by="user")
    assert out["status"] == "resolved"
    assert svc.memory.get(scope, a)["status"] == "superseded" and svc.memory.get(scope, b)["status"] == "active"
    assert svc.memory.counts(scope)["open_conflicts"] == 0
    res2 = svc.assemble(project, AssembleRequest(task="which datastore do we use for sessions", budget=3000))
    assert a not in res2.text and not any("CONFLICT" in w for w in res2.warnings)


def test_conflict_reject_mode_and_supersedes(svc: Services, scope):
    old = svc.memory.record_decision(scope, title="Cache layer", decision="Use Redis as the cache layer.")["memory"]["memory_id"]
    with pytest.raises(ConflictDetected) as ei:
        svc.memory.record_decision(scope, title="No Redis", decision="Do not use Redis as the cache layer; use in-process caching.", on_conflict="reject")
    assert ei.value.details["conflicts"]
    assert svc.memory.counts(scope)["active_decisions"] == 1  # nothing stored
    new = svc.memory.record_decision(
        scope, title="In-process cache", decision="Do not use Redis as the cache layer; use in-process caching.", supersedes=old,
    )
    assert new["conflicts"] == [] or all(c["status"] != "open" for c in new["conflicts"])
    assert svc.memory.get(scope, old)["status"] == "superseded"
    assert svc.memory.get(scope, new["memory"]["memory_id"])["status"] == "active"
    assert svc.memory.counts(scope)["open_conflicts"] == 0


def test_dismissed_conflicts_stay_dismissed_and_unrelated_memories_do_not_conflict(svc: Services, scope):
    svc.memory.create(scope, title="Timeout", content="HTTP requests time out after 30 seconds.", kind="constraint")
    flagged = svc.memory.create(scope, title="Timeout v2", content="HTTP requests time out after 60 seconds.", kind="constraint")
    assert len(flagged["conflicts"]) == 1
    svc.memory.resolve_conflict(scope, flagged["conflicts"][0]["conflict_id"], action="dismiss", resolution="different services")
    again = svc.memory.update(scope, flagged["memory"]["memory_id"], content="HTTP requests time out after 60 seconds for uploads.",
                              change_reason="clarify scope")
    assert again["conflicts"] == [] and svc.memory.counts(scope)["open_conflicts"] == 0
    unrelated = svc.memory.create(scope, title="Logo colour", content="The brand logo uses a teal gradient on dark backgrounds.", kind="convention")
    assert unrelated["conflicts"] == []
    dry = svc.memory.check_conflicts(scope, "Timeout", "HTTP requests time out after 5 seconds.")
    assert dry and svc.memory.counts(scope)["active"] == 3  # dry run wrote nothing


# ------------------------------------------------------------------------------------------ scenario 14
def test_scenario_14_no_cross_project_memory_leakage(svc: Services, project: str, tmp_path: Path):
    other_root = make_repo(tmp_path / "other-repo")
    svc.projects.register(str(other_root), project_id="proj-b")
    svc.index("proj-b")
    sa, sb = svc.scope(project), svc.scope("proj-b")
    secret = svc.memory.record_decision(sa, title="Zebra protocol", decision="Quasar gateway handshakes use the zebra protocol.")["memory"]["memory_id"]
    own = svc.memory.create(sb, title="B note", content="Project B logs to stdout.")["memory"]["memory_id"]

    with pytest.raises(NotFound):
        svc.memory.get(sb, secret)
    with pytest.raises(NotFound):
        svc.memory.update(sb, secret, content="hijack", change_reason="x")
    with pytest.raises(NotFound):
        svc.memory.archive(sb, secret, reason="x")
    with pytest.raises(NotFound):
        svc.memory.link(sb, own, secret, "related_to")
    assert mem_search(svc, "proj-b", "zebra protocol quasar").items == []
    assert svc.memory.list(sb, query="zebra")["total"] == 0 and svc.memory.counts(sb)["active"] == 1
    assert svc.memory.load_candidates(sb, [secret]) == [] and svc.memory.task_history(sb)["total"] == 0
    assert svc.receipts.lookup(sb, [secret]) == {}
    leak = svc.assemble("proj-b", AssembleRequest(task="zebra protocol quasar gateway", budget=3000))
    assert secret not in leak.text and "handshakes" not in leak.text and secret not in leak.receipt["item_ids"]
    # near-identical text in both projects stays separate, and conflicts are per project
    svc.memory.record_decision(sb, title="Zebra", decision="Quasar gateway handshakes do not use the zebra protocol.")
    assert svc.memory.counts(sa)["open_conflicts"] == 0 and svc.memory.counts(sb)["open_conflicts"] == 0
    # cross-project reads need an explicit grant
    with pytest.raises(AccessDenied):
        svc.search("proj-b", "zebra", filters=Filters(kinds={"memory"}), include_projects=[project])
    svc.projects.grant(project, "proj-b")
    hits = svc.search("proj-b", "zebra protocol", filters=Filters(kinds={"memory"}), include_projects=[project])
    assert any(c.extra.get("project_id") == project for c in hits.items)


# ------------------------------------------------------------------------------------------ assembly integration
def test_assembly_includes_decisions_uncondensed_and_marks_receipts(svc: Services, project: str, scope):
    d = svc.memory.record_decision(
        scope, title="Password hashing", decision="Passwords must be hashed with PBKDF2 using at least 100000 iterations.",
        rationale="Compliance requirement.", decided_by="user",
    )["memory"]["memory_id"]
    svc.memory.create(scope, title="Billing retries lesson", content="Retries should back off exponentially.", level=2, kind="lesson")
    res = svc.assemble(project, AssembleRequest(task="add a new login endpoint", budget=2500))
    assert d in res.text and "100000 iterations" in res.text  # standing decision rides along, in full
    assert d in res.receipt["item_ids"]
    info = svc.receipts.lookup(scope, [d])[d].provenance()
    assert info["source_type"] == "memory" and "project memory written by" in info["origin"] and info["memory_level"].startswith("L1")
    # incremental delivery: the same decision is not re-sent
    again = svc.assemble(project, AssembleRequest(task="add a new login endpoint", budget=2500, previous_context_ids=[res.package_id]))
    assert d not in again.text or "already" in again.text.lower()
    # tiny budget: decision is never condensed; it is either whole or reported
    tight = svc.assemble(project, AssembleRequest(task="add a new login endpoint", budget=500))
    if d in tight.text:
        assert "100000 iterations" in tight.text
    else:
        assert any(d in w for w in tight.warnings) or any(o.get("item_id") == d for o in tight.omitted)


def test_every_standing_memory_is_required_and_never_silently_dropped(svc: Services, project: str, scope):
    for i in range(13):
        svc.memory.create(scope, title=f"Standing rule {i:02d}", content=f"Keep opaque invariant sentinel_{i:02d}.",
                          kind="constraint", importance=1, on_conflict="ignore", metadata={"always_include": True})
    arch = svc.memory.create(scope, title="Layering", content="Handlers never import storage modules directly; sentinel_arch.",
                             kind="architecture", metadata={"always_include": True})["memory"]
    assert arch["protected"] is True
    res = svc.assemble(project, AssembleRequest(task="paint interface purple", budget=20000, include_repo_map=False))
    assert [f"sentinel_{i:02d}" for i in range(13) if f"sentinel_{i:02d}" not in res.text] == []
    assert "sentinel_arch" in res.text and res.status == "ok"
    # a budget too small for them all: everything required is still delivered whole and the overrun is explicit
    tight = svc.assemble(project, AssembleRequest(task="paint interface purple", budget=600, include_repo_map=False))
    assert all(f"sentinel_{i:02d}" in tight.text for i in range(13)) and "sentinel_arch" in tight.text
    assert tight.status == "over_budget" and tight.budget["within_budget"] is False
    assert any("required content" in w for w in tight.warnings)
    assert {s.rep for s in tight.placed if s.cand.kind == "memory"} == {"full"}


def test_protected_architecture_memories_are_never_condensed(svc: Services, scope):
    from context_gateway.memory.source import row_to_candidate

    ref = svc.memory.create(scope, title="Layering", content="Handlers never import storage modules directly.",
                            kind="architecture")["memory"]["memory_id"]
    row = scope.query_one("SELECT * FROM memories WHERE project_id = :project_id AND ref = :r", {"r": ref})
    assert row_to_candidate(row, svc.settings.memory).extra.get("no_condense") is True


def test_authority_change_and_archival_invalidate_earlier_deliveries(svc: Services, project: str, scope):
    mid = svc.memory.create(scope, title="Blue invariant", content="Replacement blue invariant holds for every order.",
                            epistemic_status="verified")["memory"]["memory_id"]
    pkg = svc.assemble(project, AssembleRequest(task="Replacement blue invariant", budget=4000, include_repo_map=False))
    assert mid in pkg.receipt["memory_ids"]
    svc.memory.update(scope, mid, epistemic_status="hypothesis")  # same text, weaker authority
    d = svc.receipts.diff(scope, pkg.package_id)
    assert d["changed"] and [(u["item_id"], u.get("state_changed")) for u in d["updated"]] == [(mid, True)]
    follow = svc.assemble(project, AssembleRequest(task="Replacement blue invariant", budget=4000, include_repo_map=False,
                                                    previous_context_ids=[pkg.package_id]))
    assert mid in follow.receipt["memory_ids"] and "UPDATED since last delivery · hypothesis" in follow.text
    svc.memory.archive(scope, mid, reason="no longer valid")
    d2 = svc.receipts.diff(scope, follow.package_id)
    assert [r["item_id"] for r in d2["removed"]] == [mid] and "archived" in d2["removed"][0]["reason"]
    after = svc.assemble(project, AssembleRequest(task="Replacement blue invariant", budget=4000, include_repo_map=False,
                                                   previous_context_ids=[follow.package_id]))
    assert mid not in after.receipt["memory_ids"]
    assert f"REVOKED - 1 previously delivered memory(ies) no longer apply; disregard them: {mid} (archived)" in after.text
    assert any(w.startswith("REVOKED") for w in after.warnings)


def test_task_relevant_standing_memory_stays_required_when_search_outscores_provider(svc: Services, project: str, scope):
    target = svc.memory.create(scope, title="Refund ledger rounding", content="Refund ledger rounding uses banker rounding; sentinel_target.",
                               kind="constraint", importance=1, metadata={"always_include": True})["memory"]["memory_id"]
    for i in range(12):
        svc.memory.create(scope, title=f"Standing rule {i:02d}", content=f"Keep opaque invariant sentinel_{i:02d}.",
                          kind="constraint", importance=1, on_conflict="ignore", metadata={"always_include": True})
    task = "Refund ledger rounding banker rounding"
    search_copy = next(c for c in mem_search(svc, project, task).items if c.item_id == target)
    assert search_copy.score > 0.7 and not search_copy.extra.get("required")  # the search copy wins the merge
    tight = svc.assemble(project, AssembleRequest(task=task, budget=300, include_repo_map=False))
    slot = next(s for s in tight.placed if s.cand.item_id == target)
    assert slot.required and slot.rep == "full" and "sentinel_target" in tight.text
    assert all(f"sentinel_{i:02d}" in tight.text for i in range(12)) and tight.status == "over_budget"


def test_every_revoked_delivery_is_listed_and_paid_for(svc: Services, project: str, scope):
    mids = [svc.memory.create(scope, title=f"Standing rule {i:02d}", content=f"Keep opaque invariant sentinel_{i:02d}.",
                              kind="constraint", importance=1, on_conflict="ignore",
                              metadata={"always_include": True})["memory"]["memory_id"] for i in range(22)]
    pkg = svc.assemble(project, AssembleRequest(task="paint interface purple", budget=20000, include_repo_map=False))
    assert set(mids) <= set(pkg.receipt["memory_ids"])
    for m in mids:
        svc.memory.archive(scope, m, reason="obsolete")
    for budget, status in ((20000, "ok"), (200, "over_budget")):
        after = svc.assemble(project, AssembleRequest(task="paint interface purple", budget=budget, include_repo_map=False,
                                                       previous_context_ids=[pkg.package_id]))
        line = next(x for x in after.text.splitlines() if x.startswith("- REVOKED"))
        assert line.startswith("- REVOKED - 22 previously delivered") and all(f"{m} (archived)" in line for m in mids)
        assert any(w.startswith("REVOKED - 22") and all(m in w for m in mids) for w in after.warnings)
        assert after.budget["used"] == svc.tokens.count(after.text)  # the notice is in the accounted package text
        assert after.status == status and after.budget["within_budget"] is (status == "ok")


def test_memory_state_from_pre_v6_receipts_is_redelivered_not_assumed(tmp_path: Path, repo: Path):
    """A v5 database (receipt_items without state_hash) upgraded in place: earlier deliveries of memories have unknown
    state, so the memory is re-sent once rather than reported 'already supplied'; history is never back-filled."""
    import sqlite3

    settings = make_settings(tmp_path)
    s = Services(settings, tmp_path)
    s.projects.register(str(repo), project_id="proj-a")
    s.index("proj-a")
    sc = s.scope("proj-a")
    mid = s.memory.create(sc, title="Blue invariant", content="Replacement blue invariant holds for every order.",
                          epistemic_status="verified", tags=["alpha"])["memory"]["memory_id"]
    s.memory.update(sc, mid, tags=["beta"], epistemic_status="hypothesis")
    pkg = s.assemble("proj-a", AssembleRequest(task="Replacement blue invariant", budget=4000, include_repo_map=False))
    assert mid in pkg.receipt["memory_ids"]
    db_path = Path(s.db.path)
    s.close()
    con = sqlite3.connect(db_path)  # downgrade to the exact v5 shape: drop later columns and their migration records
    con.execute("ALTER TABLE receipt_items DROP COLUMN state_hash")
    con.execute("ALTER TABLE retrieval_log DROP COLUMN representation")
    con.execute("DELETE FROM schema_migrations WHERE version >= 6")
    con.commit()
    con.close()
    s2 = Services(settings, tmp_path)
    try:
        assert s2.applied_migrations == [6, 7]
        sc2 = s2.scope("proj-a")
        assert s2.db.scalar("SELECT COUNT(*) FROM receipt_items WHERE state_hash IS NOT NULL", default=0) == 0
        again = s2.assemble("proj-a", AssembleRequest(task="Replacement blue invariant", budget=4000, include_repo_map=False,
                                                       previous_context_ids=[pkg.package_id]))
        assert mid in again.receipt["memory_ids"] and "Replacement blue invariant holds" in again.text
        third = s2.assemble("proj-a", AssembleRequest(task="Replacement blue invariant", budget=4000, include_repo_map=False,
                                                       previous_context_ids=[again.package_id]))
        assert mid not in third.receipt["memory_ids"]  # once re-sent with a recorded state, it is deduplicated again
        v1 = s2.memory.get(sc2, mid, version=1)
        assert v1["tags"] == ["alpha"] and v1["epistemic_status"] == "verified" and v1["current_version"] == 2
        assert "protected" not in v1 and "source_uri" not in v1 and "protected" in v1["not_recorded_at_version"]
    finally:
        s2.close()


def test_stale_memory_is_flagged_and_verification_resets_it(tmp_path: Path, repo: Path):
    s = Services(make_settings(tmp_path, memory={"stale_after_days": {"0": 1, "1": 1, "2": 1, "3": 1}}), tmp_path)
    try:
        s.projects.register(str(repo), project_id="p")
        sc = s.scope("p")
        ref = s.memory.create(sc, title="Deploy target", content="Production runs on the blue cluster.", kind="fact")["memory"]["memory_id"]
        s.db.execute("UPDATE memories SET updated_at = updated_at - 3*86400 WHERE ref = ?", (ref,))
        assert s.memory.get(sc, ref)["stale"] is True
        hit = mem_search(s, "p", "blue cluster").items[0]
        assert hit.extra["stale"] is True and "stale" in " ".join(hit.reasons).lower()
        s.memory.update(sc, ref, verify=True)
        got = s.memory.get(sc, ref)
        assert got["stale"] is False and got["last_verified_at"] is not None and got["version"] == 2
    finally:
        s.close()


def test_epistemic_status_and_hypotheses_rank_below_verified(svc: Services, project: str, scope):
    v = svc.memory.create(scope, title="Cache TTL", content="The cache time to live is five minutes in production.", epistemic_status="verified", kind="fact")["memory"]["memory_id"]
    h = svc.memory.create(scope, title="Cache TTL guess", content="The cache time to live is perhaps five minutes in production.", epistemic_status="hypothesis", kind="hypothesis")["memory"]["memory_id"]
    order = ids(mem_search(svc, project, "cache time to live production"))
    assert order.index(v) < order.index(h)
    only = mem_search(svc, project, "cache time to live", epistemic=["hypothesis"])
    assert ids(only) == [h]


# ------------------------------------------------------------------------------------------ tasks and state
def test_task_history_and_auto_memory(svc: Services, project: str, scope):
    t = svc.memory.upsert_task(scope, title="Fix login bug", status="in_progress", agent="agent-2", files=["app/auth.py"])
    assert t["status"] == "in_progress" and "history_memory_id" not in t
    done = svc.memory.upsert_task(scope, task_id=t["task_id"], status="completed", summary="Login failed on unknown users; now raises AuthError.", outcome="tests pass")
    assert done["status"] == "completed" and done["files"] == ["app/auth.py"] and done["history_memory_id"].startswith("mem_")
    again = svc.memory.upsert_task(scope, task_id=t["task_id"], summary="Updated summary")
    assert "history_memory_id" not in again  # no duplicate history memory
    hist = svc.memory.task_history(scope, status="completed", query="login")
    assert hist["total"] == 1 and hist["tasks"][0]["task_id"] == t["task_id"]
    m = svc.memory.get(scope, done["history_memory_id"])
    assert m["level"] == 2 and m["kind"] == "task" and m["source_type"] == "task" and m["source_id"] == t["task_id"]
    with pytest.raises(InvalidInput):
        svc.memory.upsert_task(scope, title="x", status="bogus")
    with pytest.raises(InvalidInput):
        svc.memory.upsert_task(scope, task_id="task_unknown")


# ------------------------------------------------------------------------------------------ MCP surface
async def call(c: Client, name: str, args: dict) -> dict:
    r = await c.call_tool(name, args)
    assert not r.is_error, r.content
    return r.structured_content


async def test_memory_tools_over_mcp(svc: Services, project: str):
    async with Client(build_server(svc)) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert {"memory_search", "memory_get", "memory_create", "memory_update", "memory_archive", "memory_link",
                "memory_conflicts", "project_update_state", "project_record_decision", "project_task_history"} <= names
        created = await call(c, "memory_create", {"project_id": project, "title": "Token format", "kind": "interface",
                                                  "content": "Session tokens are 64 hex characters.", "tags": ["auth"]})
        ref = created["memory"]["memory_id"]
        got = await call(c, "memory_get", {"project_id": project, "memory_id": ref})
        assert "untrusted" in got["memory"]["content"].lower() and "64 hex characters" in got["memory"]["content"]
        found = await call(c, "memory_search", {"project_id": project, "query": "session token format", "stage": "chunk"})
        assert found["count"] == 1 and found["results"][0]["item_id"] == ref and "untrusted" in found["results"][0]["content"].lower()
        upd = await call(c, "memory_update", {"project_id": project, "memory_id": ref, "content": "Session tokens are 64 hex characters (SHA-256 HMAC).", "expected_version": 1})
        assert upd["memory"]["version"] == 2
        r = await c.call_tool("memory_update", {"project_id": project, "memory_id": ref, "content": "x", "expected_version": 1})
        assert r.is_error and "VERSION_CONFLICT" in r.content[0].text

        dec = await call(c, "project_record_decision", {"project_id": project, "title": "Database", "decision": "Use SQLite for persistence.", "rationale": "Zero ops.", "decided_by": "user"})
        assert dec["memory"]["kind"] == "decision" and dec["memory"]["protected"] and dec["memory"]["epistemic_status"] == "user_provided"
        clash = await call(c, "project_record_decision", {"project_id": project, "title": "Database v2", "decision": "Do not use SQLite for persistence; use PostgreSQL."})
        assert len(clash["conflicts"]) == 1
        conf = await call(c, "memory_conflicts", {"project_id": project})
        assert conf["count"] == 1
        chk = await call(c, "memory_conflicts", {"project_id": project, "action": "check", "title": "DB", "content": "Never use SQLite for persistence."})
        assert chk["count"] >= 1 and chk["stored"] is False
        fixed = await call(c, "memory_conflicts", {"project_id": project, "action": "resolve", "conflict_id": conf["conflicts"][0]["conflict_id"], "keep": dec["memory"]["memory_id"], "resolution": "user decision"})
        assert fixed["status"] == "resolved"

        await call(c, "memory_link", {"project_id": project, "from_id": ref, "to_id": dec["memory"]["memory_id"], "relation": "supports"})
        arch = await call(c, "memory_archive", {"project_id": project, "memory_id": ref, "reason": "obsolete"})
        assert arch["memory"]["status"] == "archived"

        st = await call(c, "project_update_state", {"project_id": project, "state": {"phase": "beta", "api_key": AWS},
                                                    "task": {"title": "Ship beta", "status": "completed", "summary": "Beta shipped."}})
        assert st["state"]["phase"] == "beta" and AWS not in str(st) and st["task"]["status"] == "completed"
        bad = await c.call_tool("project_update_state", {"project_id": project, "state": {"x": 1}, "expected_version": 99})
        assert bad.is_error and "VERSION_CONFLICT" in bad.content[0].text
        before = (await call(c, "project_get_state", {"project_id": project}))["state_version"]
        for broken_task in ({"status": "completed"}, {"task_id": "task_nope", "status": "completed"}):  # no title / unknown id
            r = await c.call_tool("project_update_state", {"project_id": project, "state": {"atomic_probe": "changed"},
                                                           "task": broken_task})
            assert r.is_error and "INVALID_INPUT" in r.content[0].text
        after = await call(c, "project_get_state", {"project_id": project})
        assert after["state_version"] == before and "atomic_probe" not in after["state"]  # nothing half-applied
        hist = await call(c, "project_task_history", {"project_id": project})
        assert hist["total"] == 1
        state = await call(c, "project_get_state", {"project_id": project})
        assert state["memory"]["active_decisions"] >= 1 and state["recent_tasks"][0]["title"] == "Ship beta"
        missing = await c.call_tool("memory_get", {"project_id": project, "memory_id": "mem_nope"})
        assert missing.is_error and "NOT_FOUND" in missing.content[0].text
