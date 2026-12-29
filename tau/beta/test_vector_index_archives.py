"""tau/beta: archive-aware ExactVectorIndex."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import pytest

from hellen_storage.psi.contracts.alpha import (
    EmbeddingRef,
    VectorIndexStats,
)
from hellen_storage.psi.contracts.beta import ExactVectorIndex

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def ref(
    name: str,
    archive_id: str = "legacy",
    *,
    model_key: str = "clip@1",
    dimension: int = 2,
) -> EmbeddingRef:
    return EmbeddingRef(
        content_hash=hashlib.sha256(name.encode()).hexdigest(),
        model_key=model_key,
        dimension=dimension,
        dtype="float32",
        normalized=False,
        source_hash=hashlib.sha256(f"src:{name}".encode()).hexdigest(),
        producer="test",
        created_at=NOW,
        archive_id=archive_id,
    )


def test_archive_isolation_same_content_and_model() -> None:
    index = ExactVectorIndex()
    legacy = ref("same", "legacy")
    other = ref("same", "archive-a")
    assert legacy.content_hash == other.content_hash
    assert legacy.model_key == other.model_key

    index.upsert(legacy, (1.0, 0.0))
    index.upsert(other, (0.0, 1.0))

    default_hits = index.search([1.0, 0.0], "clip@1")
    assert [(hit.ref.archive_id, hit.archive_id, hit.score) for hit in default_hits] == [
        ("legacy", "legacy", 1.0)
    ]
    a_hits = index.search([1.0, 0.0], "clip@1", archive_id="archive-a")
    assert [(hit.ref.archive_id, hit.content_hash) for hit in a_hits] == [
        ("archive-a", other.content_hash)
    ]

    all_hits = index.search([1.0, 0.0], "clip@1", archive_id=None)
    assert [hit.ref.archive_id for hit in all_hits] == ["legacy", "archive-a"]
    # Разные архивы не смешивают векторы и model spaces.
    assert index.search([1.0, 0.0], "clip@1", archive_id="archive-b") == ()
    assert index.search([1.0, 0.0], "clip@1", archive_id="archive-a")[0].ref == other

    assert index.list_refs() == (legacy,)
    assert index.list_refs(archive_id="archive-a") == (other,)
    assert index.list_refs(archive_id=None) == tuple(
        sorted(
            (legacy, other), key=lambda item: (item.archive_id, item.model_key, item.content_hash)
        )
    )
    assert len(index) == 2


def test_stats_and_rebuild_archives() -> None:
    index = ExactVectorIndex()
    legacy = ref("same", "legacy")
    other = ref("same", "archive-a")
    index.upsert(legacy, (1.0, 0.0))
    index.upsert(other, (1.0, 0.0))

    assert index.stats() == VectorIndexStats(
        count=1,
        models=1,
        model_keys=("clip@1",),
        dimensions=(2,),
        archives=("legacy",),
    )
    assert index.stats(archive_id="archive-a").count == 1
    all_stats = index.stats(archive_id=None)
    assert all_stats.count == 2
    assert all_stats.archives == ("archive-a", "legacy")
    assert all_stats.archive_count == 2

    index.rebuild([(legacy, (1.0, 0.0)), (other, (1.0, 0.0))])
    assert index.stats(archive_id=None).count == 2
    assert index.stats().count == 1


def test_delete_clear_archive_aware() -> None:
    index = ExactVectorIndex()
    legacy = ref("same", "legacy")
    other = ref("same", "archive-a")
    index.upsert(legacy, (1.0, 0.0))
    index.upsert(other, (1.0, 0.0))

    assert index.delete(legacy.content_hash) is True
    assert index.list_refs(archive_id=None) == (other,)
    assert index.delete(legacy.content_hash) is False
    assert index.delete(other.content_hash, archive_id="archive-a") is True
    assert index.list_refs(archive_id=None) == ()

    index.upsert(legacy, (1.0, 0.0))
    index.upsert(other, (1.0, 0.0))
    index.clear("clip@1")
    assert index.list_refs(archive_id=None) == (other,)
    index.clear(archive_id="archive-a")
    assert index.list_refs(archive_id=None) == ()
    index.upsert(legacy, (1.0, 0.0))
    index.upsert(other, (1.0, 0.0))
    index.clear(archive_id=None)
    assert len(index) == 0


def test_model_and_dimension_isolation_preserved_in_archives() -> None:
    index = ExactVectorIndex()
    first = ref("same", "legacy")
    other_model = ref("same", "legacy", model_key="other@1")
    index.upsert(first, (1.0, 0.0))
    index.upsert(other_model, (0.0, 1.0))

    assert [hit.content_hash for hit in index.search([1.0, 0.0], "clip@1")] == [first.content_hash]
    with pytest.raises(ValueError):
        index.upsert(ref("other-dim", "legacy", dimension=3), (1.0, 0.0, 0.0))
    # Другой архив — отдельная partition; dimension может отличаться.
    index.upsert(ref("same", "archive-a", dimension=3), (1.0, 0.0, 0.0))
    assert index.stats(archive_id="archive-a").dimensions == (3,)


def test_object_binding_preserved_and_filterable() -> None:
    index = ExactVectorIndex()
    bound = EmbeddingRef(
        content_hash=hashlib.sha256(b"bound").hexdigest(),
        model_key="clip@1",
        dimension=2,
        dtype="float32",
        normalized=False,
        source_hash=hashlib.sha256(b"src-bound").hexdigest(),
        producer="test",
        created_at=NOW,
        archive_id="legacy",
        object_id="e-1",
        object_kind="document",
    )
    unbound = ref("unbound", "legacy")
    index.upsert(bound, (1.0, 0.0))
    index.upsert(unbound, (0.8, 0.6))

    hits = index.search([1.0, 0.0], "clip@1", filters=lambda item: item.object_id == "e-1")
    assert len(hits) == 1
    assert hits[0].object_id == "e-1"
    assert hits[0].object_kind == "document"
    assert hits[0].ref.object_id == "e-1"
    assert hits[0].ref.object_kind == "document"

    all_hits = index.search([1.0, 0.0], "clip@1")
    assert all_hits[0].object_id == "e-1"
    assert all_hits[1].object_id is None
    assert all_hits[1].object_kind is None
