"""The optional IVF vector index: agreement with the exact scan, isolation, invalidation, filters and bounds."""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from pathlib import Path

import pytest

from context_gateway.embeddings.base import pack
from context_gateway.embeddings.ivf import IvfBackend
from context_gateway.embeddings.vectors import BruteForceBackend, _StoredVectors
from context_gateway.services import Services

from .conftest import make_settings

DIM = 24


def _unit(rng: random.Random, centre: list[float] | None = None, spread: float = 0.15) -> list[float]:
    v = [rng.gauss(0, 1) for _ in range(DIM)] if centre is None else [c + rng.gauss(0, spread) for c in centre]
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


def _clustered(n: int, clusters: int = 12, seed: int = 1) -> tuple[list[list[float]], list[list[float]]]:
    rng = random.Random(seed)
    centres = [_unit(rng) for _ in range(clusters)]
    return [_unit(rng, centres[i % clusters]) for i in range(n)], centres


def _put(backend, scope, vectors: list[list[float]], start: int = 1, owner_type: str = "chunk", model: str = "m") -> None:
    backend.upsert(scope, owner_type, model, [(start + i, f"h{start + i}", pack(v), DIM) for i, v in enumerate(vectors)])
    scope.bump_data_version()


@pytest.fixture
def world(tmp_path: Path) -> Iterator[tuple[Services, Path]]:
    root = tmp_path / "repo"
    root.mkdir()
    svc = Services(make_settings(tmp_path), tmp_path)
    for pid in ("p", "other"):
        svc.projects.register(str(root), project_id=pid)
    yield svc, root
    svc.close()


def ids(rows: list[tuple[int, float]]) -> list[int]:
    return [i for i, _ in rows]


def make_ivf(scope, vectors, **kw) -> IvfBackend:
    ivf = IvfBackend(min_vectors=1, duty=1.0, **kw)
    _put(ivf, scope, vectors)
    assert ivf.wait_ready(scope, "chunk", "m", DIM, timeout=60)
    return ivf


def test_probing_every_list_equals_the_exact_scan(world):
    svc, _ = world
    sc = svc.scope("p")
    vecs, centres = _clustered(400)
    ivf = make_ivf(sc, vecs, nlist=10, nprobe=10)
    exact = BruteForceBackend()
    rng = random.Random(9)
    for _ in range(15):
        q = _unit(rng, rng.choice(centres), 0.3)
        assert ivf.search(sc, "chunk", "m", q, 10) == exact.search(sc, "chunk", "m", q, 10)
    ivf.close()


def test_default_probing_keeps_recall_on_clustered_data(world):
    svc, _ = world
    sc = svc.scope("p")
    vecs, centres = _clustered(1500)
    ivf = make_ivf(sc, vecs)
    exact = BruteForceBackend()
    rng = random.Random(4)
    recalls = []
    for _ in range(40):
        q = _unit(rng, rng.choice(centres), 0.2)
        truth = set(ids(exact.search(sc, "chunk", "m", q, 10)))
        recalls.append(len(truth & set(ids(ivf.search(sc, "chunk", "m", q, 10)))) / 10)
    assert sum(recalls) / len(recalls) >= 0.9
    assert ivf.describe()["indexes"][0]["lists"] > 1
    ivf.close()


def test_below_min_vectors_is_the_exact_scan_and_builds_nothing(world):
    svc, _ = world
    assert svc.embeddings.status()["vector_backend"] == "bruteforce"
    assert "index" not in svc.embeddings.status()
    sc = svc.scope("p")
    vecs, _ = _clustered(50)
    ivf = IvfBackend(min_vectors=100)
    _put(ivf, sc, vecs)
    assert ids(ivf.search(sc, "chunk", "m", vecs[3], 1)) == [4]
    assert ivf.describe()["indexes"] == []
    ivf.close()


def test_vector_spaces_never_mix(world):
    svc, _ = world
    sc, other = svc.scope("p"), svc.scope("other")
    vecs, _ = _clustered(200)
    ivf = make_ivf(sc, vecs)
    q = vecs[0]
    _put(ivf, other, [q], start=900)  # same vector, other project
    _put(ivf, sc, [q], start=901, owner_type="memory")  # other owner type
    _put(ivf, sc, [q], start=902, model="other-model")  # other model
    got = ids(ivf.search(sc, "chunk", "m", q, 5))
    assert got[0] == 1 and not {900, 901, 902} & set(got)
    assert ids(ivf.search(other, "chunk", "m", q, 5)) == [900]  # tiny space: exact path, own project only
    ivf.close()


def test_changes_are_visible_without_a_rebuild(world):
    svc, _ = world
    sc = svc.scope("p")
    vecs, centres = _clustered(300)
    ivf = make_ivf(sc, vecs)
    probe = _unit(random.Random(77), centres[3], 0.02)
    _put(ivf, sc, [probe], start=1000)
    assert ids(ivf.search(sc, "chunk", "m", probe, 1)) == [1000]
    ivf.delete(sc, "chunk", [1000])
    sc.bump_data_version()
    assert 1000 not in ids(ivf.search(sc, "chunk", "m", probe, 20))
    # an existing owner whose content (hash) changed moves to the right list
    moved = _unit(random.Random(5), centres[7], 0.02)
    ivf.upsert(sc, "chunk", "m", [(2, "changed", pack(moved), DIM)])
    sc.bump_data_version()
    assert ids(ivf.search(sc, "chunk", "m", moved, 1)) == [2]
    assert ivf.describe()["indexes"][0]["ready"] and ivf.describe()["indexes"][0]["vectors"] == 300
    ivf.close()


def test_writes_by_another_process_are_picked_up(world):
    svc, _ = world
    sc = svc.scope("p")
    vecs, centres = _clustered(300)
    ivf = make_ivf(sc, vecs)
    probe = _unit(random.Random(8), centres[1], 0.02)
    # another process writes straight to the table and bumps the data version; this backend sees only the new version
    _StoredVectors.upsert(ivf, sc, "chunk", "m", [(2000, "x", pack(probe), DIM)])
    sc.bump_data_version()
    assert ids(ivf.search(sc, "chunk", "m", probe, 1)) == [2000]
    ivf.close()


def test_bulk_changes_rebuild_and_meanwhile_answers_stay_exact(world):
    svc, _ = world
    sc = svc.scope("p")
    vecs, _ = _clustered(600)
    ivf = make_ivf(sc, vecs)
    ivf.delete(sc, "chunk", list(range(1, 451)))  # more than the in-line limit and the index halves
    sc.bump_data_version()
    q = vecs[500]
    first = ivf.search(sc, "chunk", "m", q, 3)
    assert ids(first) == ids(BruteForceBackend().search(sc, "chunk", "m", q, 3))
    assert ivf.wait_ready(sc, "chunk", "m", DIM, timeout=60)
    assert ivf.describe()["indexes"][0]["vectors"] == 150
    assert ids(ivf.search(sc, "chunk", "m", q, 3)) == ids(first)
    ivf.close()


def test_allowlists_filter_before_top_k(world):
    svc, _ = world
    sc = svc.scope("p")
    vecs, centres = _clustered(1200)
    ivf = make_ivf(sc, vecs)
    exact = BruteForceBackend()
    q = _unit(random.Random(2), centres[0], 0.1)
    assert ivf.search(sc, "chunk", "m", q, 5, set()) == []
    few = set(range(100, 108))  # narrower than the probed lists: ranked exactly
    assert ivf.search(sc, "chunk", "m", q, 5, few) == exact.search(sc, "chunk", "m", q, 5, few)
    # best matches excluded by the filter: the index keeps probing instead of returning a short list
    best = set(ids(exact.search(sc, "chunk", "m", q, 100)))
    wide = set(range(1, 1201)) - best
    got = ids(ivf.search(sc, "chunk", "m", q, 10, wide))
    assert len(got) == 10 and set(got) <= wide
    ivf.close()


def test_index_count_is_bounded(world):
    svc, _ = world
    sc = svc.scope("p")
    vecs, _ = _clustered(120)
    ivf = IvfBackend(min_vectors=1, duty=1.0, max_indexes=2)
    for m in ("a", "b", "c"):
        _put(ivf, sc, vecs, model=m)
        assert ivf.wait_ready(sc, "chunk", m, DIM, timeout=60)
    assert len(ivf.describe()["indexes"]) == 2
    ivf.close()


def test_wrong_dimension_query_degrades_to_exact_without_error(world):
    svc, _ = world
    sc = svc.scope("p")
    vecs, _ = _clustered(100)
    ivf = make_ivf(sc, vecs)
    assert ivf.search(sc, "chunk", "m", [1.0, 0.0, 0.0], 3) == []
    assert not ivf.wait_ready(sc, "chunk", "m", 3, timeout=30)
    assert ivf.search(sc, "chunk", "m", [1.0, 0.0, 0.0], 3) == []
    assert any(i["error"] for i in ivf.describe()["indexes"] if i["dim"] == 3)
    ivf.close()


def test_candidate_cache_serves_repeats_stays_correct_and_is_bounded(world):
    svc, _ = world
    sc = svc.scope("p")
    vecs, centres = _clustered(300)
    ivf = make_ivf(sc, vecs)
    q = _unit(random.Random(2), centres[1], 0.1)
    first = ivf.search(sc, "chunk", "m", q, 10)
    reads = []
    original = ivf._fetch
    ivf._fetch = lambda *a: reads.append(len(a[-1])) or original(*a)
    assert ivf.search(sc, "chunk", "m", q, 10) == first and reads == []  # served from memory
    moved = _unit(random.Random(6), centres[5], 0.02)  # an owner's content changes: the stale cached vector must not score
    target = first[0][0]
    ivf.upsert(sc, "chunk", "m", [(target, "new-content", pack(moved), DIM)])
    sc.bump_data_version()
    top = ivf.search(sc, "chunk", "m", moved, 1)
    assert [i for i, _ in top] == [target] and top[0][1] > 0.999  # scored with the new vector, not the cached old one
    ivf.close()
    assert ivf.describe()["vector_cache"]["entries"] == 0


def test_candidate_cache_never_exceeds_its_byte_budget(world):
    svc, _ = world
    sc = svc.scope("p")
    vecs, centres = _clustered(300)
    ivf = make_ivf(sc, vecs, cache_mb=0)
    assert ivf.search(sc, "chunk", "m", vecs[0], 10) and ivf.describe()["vector_cache"]["entries"] == 0  # disabled
    ivf.cache_bytes = 5 * (DIM * 4 + 200)
    for c in centres:
        ivf.search(sc, "chunk", "m", c, 10)
        cache = ivf.describe()["vector_cache"]
        assert 0 < cache["entries"] <= 5 and cache["bytes"] <= cache["limit_bytes"]
    ivf.close()


def test_service_wiring_status_and_close(tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("def login(user, password):\n    return hash_password(password) == user.digest\n", encoding="utf-8")
    svc = Services(make_settings(tmp_path, embedding={"vector_backend": "ivf", "ivf_min_vectors": 1}), tmp_path)
    try:
        svc.projects.register(str(root), project_id="p")
        svc.index("p")
        st = svc.embeddings.status()
        assert st["vector_backend"] == "ivf" and st["index"]["min_vectors"] == 1
        assert svc.search("p", "login password hash", mode="semantic").items
    finally:
        svc.close()
