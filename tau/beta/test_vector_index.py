"""tau/beta: ExactVectorIndex — cosine, models, chunks, filters, GC/delete."""

from __future__ import annotations

import hashlib
import math
from datetime import UTC, datetime

import pytest

from hellen_storage.psi.contracts.alpha import EmbeddingRef
from hellen_storage.psi.contracts.beta import ExactVectorIndex, VectorHit

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def ref_for(
    name: str,
    *,
    model_key: str = "clip@1",
    dimension: int = 2,
    source_hash: str | None = None,
    producer: str = "test",
    archive_id: str = "legacy",
) -> EmbeddingRef:
    content_hash = hashlib.sha256(name.encode()).hexdigest()
    return EmbeddingRef(
        content_hash=content_hash,
        model_key=model_key,
        dimension=dimension,
        dtype="float32",
        normalized=False,
        source_hash=source_hash or hashlib.sha256(f"src:{name}".encode()).hexdigest(),
        producer=producer,
        created_at=NOW,
        archive_id=archive_id,
    )


def test_search_cosine_order_k_and_min_score() -> None:
    index = ExactVectorIndex()
    a = ref_for("a")
    c = ref_for("c")
    b = ref_for("b")
    index.upsert(a, (1.0, 0.0))
    index.upsert(c, (0.6, 0.8))
    index.upsert(b, (0.0, 1.0))
    assert len(index) == 3
    assert index.list_refs() == tuple(
        sorted((a, b, c), key=lambda ref: (ref.model_key, ref.content_hash))
    )

    hits = index.search([1.0, 0.0], "clip@1")
    assert [hit.content_hash for hit in hits] == [a.content_hash, c.content_hash, b.content_hash]
    assert isinstance(hits[0], VectorHit)
    assert math.isclose(hits[0].score, 1.0, abs_tol=1e-6)
    assert math.isclose(hits[1].score, 0.6, abs_tol=1e-6)
    assert math.isclose(hits[2].score, 0.0, abs_tol=1e-6)

    assert [hit.content_hash for hit in index.search([1.0, 0.0], "clip@1", k=2)] == [
        a.content_hash,
        c.content_hash,
    ]
    assert [hit.content_hash for hit in index.search([1.0, 0.0], "clip@1", min_score=0.9)] == [
        a.content_hash
    ]


def test_multiple_models_and_fail_closed_dimension() -> None:
    index = ExactVectorIndex()
    m1 = ref_for("m1", model_key="model-a@1", dimension=2)
    m2 = ref_for("m2", model_key="model-b@1", dimension=3)
    index.upsert(m1, (1.0, 0.0))
    index.upsert(m2, (0.0, 1.0, 0.0))

    hits_a = index.search([1.0, 0.0], "model-a@1")
    assert [hit.content_hash for hit in hits_a] == [m1.content_hash]
    hits_b = index.search([0.0, 1.0, 0.0], "model-b@1")
    assert [hit.content_hash for hit in hits_b] == [m2.content_hash]

    assert index.search([1.0, 0.0], "model-c@1") == ()
    with pytest.raises(ValueError):
        index.search([1.0, 0.0, 0.0], "model-a@1")
    with pytest.raises(ValueError):
        index.upsert(ref_for("bad", model_key="model-a@1", dimension=3), (1.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        index.upsert(ref_for("bad2"), (1.0, 0.0, 0.0))


def test_chunks_and_filters() -> None:
    index = ExactVectorIndex()
    source_a = hashlib.sha256(b"doc-a").hexdigest()
    source_b = hashlib.sha256(b"doc-b").hexdigest()
    a1 = ref_for("a1", source_hash=source_a, producer="embedder-a")
    a2 = ref_for("a2", source_hash=source_a, producer="embedder-a")
    b1 = ref_for("b1", source_hash=source_b, producer="embedder-b")
    index.upsert(a1, (1.0, 0.0))
    index.upsert(a2, (0.8, 0.6))
    index.upsert(b1, (0.0, 1.0))

    filtered = index.search(
        [1.0, 0.0],
        "clip@1",
        filters=lambda ref: ref.source_hash == source_a,
    )
    assert {hit.content_hash for hit in filtered} == {a1.content_hash, a2.content_hash}
    by_producer = index.search(
        [1.0, 0.0],
        "clip@1",
        filters=lambda ref: ref.producer == "embedder-b",
    )
    assert [hit.content_hash for hit in by_producer] == [b1.content_hash]


def test_delete_clear_and_list_refs() -> None:
    index = ExactVectorIndex()
    a = ref_for("a", model_key="m1@1")
    b = ref_for("b", model_key="m1@1")
    c = ref_for("c", model_key="m2@1")
    index.upsert(a, (1.0, 0.0))
    index.upsert(b, (0.0, 1.0))
    index.upsert(c, (1.0, 0.0))
    assert index.delete(a.content_hash) is True
    assert index.delete(a.content_hash) is False
    assert index.delete(c, "m2@1") is True
    assert len(index) == 1
    assert index.list_refs() == (b,)

    index.clear("m1@1")
    assert len(index) == 0
    index.upsert(a, (1.0, 0.0))
    index.clear()
    assert index.list_refs() == ()


def test_zero_vector_and_other_rejections() -> None:
    index = ExactVectorIndex()
    a = ref_for("a")
    with pytest.raises(ValueError):
        index.upsert(a, (0.0, 0.0))
    with pytest.raises(ValueError):
        index.upsert(a, (1.0, float("nan")))
    index.upsert(a, (1.0, 0.0))
    for bad_vector in ([0.0, 0.0], [1.0, float("inf")], []):
        with pytest.raises(ValueError):
            index.search(bad_vector, "clip@1")
    with pytest.raises(ValueError):
        index.search([1.0, 0.0], "clip@1", k=0)
    with pytest.raises(ValueError):
        index.search([1.0, 0.0], "clip@1", min_score=float("nan"))
    with pytest.raises(ValueError):
        index.search([1.0, 0.0], "bad key")
    with pytest.raises(TypeError):
        index.search([1.0, 0.0], "clip@1", filters=1)  # type: ignore[arg-type]


def test_deterministic_score_tie_break() -> None:
    index = ExactVectorIndex()
    # Одинаковые направления → одинаковый score; порядок по content_hash.
    b = ref_for("tie-b")
    a = ref_for("tie-a")
    index.upsert(b, (0.0, 2.0))
    index.upsert(a, (0.0, 2.0))
    expected = sorted((a, b), key=lambda ref: ref.content_hash)
    hits = index.search([0.0, 1.0], "clip@1", k=2)
    assert [hit.content_hash for hit in hits] == [ref.content_hash for ref in expected]
    # Повторный поиск не зависит от порядка вставки.
    assert [hit.content_hash for hit in index.search([0.0, 1.0], "clip@1", k=2)] == [
        ref.content_hash for ref in expected
    ]


def test_rebuild_from_refs_and_vectors() -> None:
    index = ExactVectorIndex()
    old = ref_for("old")
    index.upsert(old, (1.0, 0.0))

    a = ref_for("a")
    b = ref_for("b")
    index.rebuild([(a, (1.0, 0.0)), (b, (0.0, 1.0))])
    assert index.list_refs() == tuple(
        sorted((a, b), key=lambda ref: (ref.model_key, ref.content_hash))
    )
    assert index.search([1.0, 0.0], "clip@1")[0].content_hash == a.content_hash

    c = ref_for("c")
    index.rebuild([c], vectors={c.content_hash: (1.0, 0.0)})
    assert index.list_refs() == (c,)
    assert index.search([1.0, 0.0], "clip@1")[0].content_hash == c.content_hash

    with pytest.raises(ValueError):
        index.rebuild([a], vectors={})
    # Rebuild атомарен: ошибка не должна затирать текущее состояние.
    assert index.list_refs() == (c,)

    index.rebuild({a: (1.0, 0.0)})
    assert index.list_refs() == (a,)


def test_exact_vector_index_implements_public_interface() -> None:
    from hellen_storage.psi.contracts.alpha import (
        IVectorIndex,
        VectorIndexStats,
    )
    from hellen_storage.psi.contracts.alpha import VectorHit as PublicVectorHit

    assert issubclass(ExactVectorIndex, IVectorIndex)
    index: IVectorIndex = ExactVectorIndex()
    assert isinstance(index, IVectorIndex)
    assert index.stats() == VectorIndexStats(count=0, models=0)

    a = ref_for("interface-a", model_key="m1@1")
    b = ref_for("interface-b", model_key="m2@1", dimension=3)
    index.upsert(a, (1.0, 0.0))
    index.upsert(b, (0.0, 1.0, 0.0))
    refs = index.list_refs()
    assert refs == tuple(sorted((a, b), key=lambda ref: (ref.model_key, ref.content_hash)))

    hits = index.search([1.0, 0.0], "m1@1")
    assert len(hits) == 1
    assert isinstance(hits[0], PublicVectorHit)
    assert hits[0].ref == a

    stats = index.stats()
    assert stats.count == 2
    assert stats.models == 2
    assert stats.model_keys == ("m1@1", "m2@1")
    assert stats.dimensions == (2, 3)

    assert index.delete(a.content_hash, "m1@1") is True
    assert index.stats().count == 1
    index.rebuild([(a, (1.0, 0.0))])
    assert index.list_refs() == (a,)
    index.clear()
    assert index.stats() == VectorIndexStats(count=0, models=0)
