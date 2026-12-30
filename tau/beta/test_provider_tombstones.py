"""tau/beta: provider_id isolation/change/migration + tombstone exclusion."""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from hellen_axis.psi.contracts.alpha import (
    Actor,
    ArtifactRef,
    Derivation,
    Entity,
    EntityId,
    Kind,
    Provenance,
)

from hellen_storage.delta.public.memory import MemoryStorage
from hellen_storage.iota.public.embeddings import (
    EMBEDDING_ROLE,
    make_embedding_artifact,
)
from hellen_storage.psi.contracts.alpha import EmbeddingRef, VectorIndexStats
from hellen_storage.psi.contracts.beta import (
    ArtifactVectorIndexBuilder,
    ExactVectorIndex,
    SqliteVectorIndex,
    rebuild_vector_index_from_storage,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
PROVENANCE = Provenance(actor=Actor.USER, source="test", at=NOW)
DERIVATION = Derivation(plugin="clip", version="1", at=NOW)


def ref(
    name: str,
    *,
    archive_id: str = "legacy",
    provider_id: str | None = None,
    dimension: int = 2,
    model_key: str = "clip@1",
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
        provider_id=provider_id,
    )


def test_exact_provider_isolation_filter_change_delete() -> None:
    index = ExactVectorIndex()
    shared = "shared"
    p1 = ref(shared, provider_id="provider-a")
    p2 = ref(shared, provider_id="provider-b")
    none = ref("none")

    index.upsert(p1, (1.0, 0.0))
    index.upsert(p2, (0.0, 1.0))
    index.upsert(none, (0.6, 0.8))
    assert len(index) == 3

    all_hits = index.search([1.0, 0.0], "clip@1")
    assert len(all_hits) == 3
    assert {hit.provider_id for hit in all_hits} == {"provider-a", "provider-b", None}

    only_a = index.search([1.0, 0.0], "clip@1", provider_id="provider-a")
    assert len(only_a) == 1
    assert only_a[0].provider_id == "provider-a"
    assert only_a[0].ref == p1
    only_b = index.search([0.0, 1.0], "clip@1", provider_id="provider-b")
    assert [hit.provider_id for hit in only_b] == ["provider-b"]

    assert index.list_refs(provider_id="provider-a") == (p1,)
    assert index.list_refs(provider_id="provider-b") == (p2,)
    stats = index.stats()
    assert stats.count == 3
    assert stats.providers == ("provider-a", "provider-b")
    assert stats.provider_ids == stats.providers
    assert index.stats().providers == ("provider-a", "provider-b")
    assert VectorIndexStats(count=0, models=0).providers == ()

    # provider change → отдельный ключ, старый provider сохраняется
    changed = ref(shared, provider_id="provider-c")
    index.upsert(changed, (1.0, 0.0))
    assert len(index) == 4
    assert index.search([1.0, 0.0], "clip@1", provider_id="provider-c")[0].ref == changed
    assert index.search([1.0, 0.0], "clip@1", provider_id="provider-a")[0].ref == p1

    # delete EmbeddingRef удаляет только свой provider
    assert index.delete(p1) is True
    assert index.search([1.0, 0.0], "clip@1", provider_id="provider-a") == ()
    assert index.search([0.0, 1.0], "clip@1", provider_id="provider-b")
    assert index.delete(p2.content_hash, provider_id="provider-b") is True
    assert index.search([0.0, 1.0], "clip@1", provider_id="provider-b") == ()

    # clear с provider фильтром
    index.clear(provider_id="provider-c")
    assert index.search([1.0, 0.0], "clip@1", provider_id="provider-c") == ()

    with pytest.raises(ValueError):
        index.search([1.0, 0.0], "clip@1", provider_id="bad id")
    with pytest.raises(ValueError):
        index.list_refs(provider_id=" ")


def test_exact_provider_dimension_isolation() -> None:
    index = ExactVectorIndex()
    p2 = ref("d2", provider_id="p2", dimension=2)
    p3 = ref("d3", provider_id="p3", dimension=3)
    index.upsert(p2, (1.0, 0.0))
    index.upsert(p3, (0.0, 1.0, 0.0))
    assert index.search([1.0, 0.0], "clip@1", provider_id="p2")[0].ref == p2
    assert index.search([0.0, 1.0, 0.0], "clip@1", provider_id="p3")
    with pytest.raises(ValueError):
        index.search([1.0, 0.0], "clip@1")


def test_sqlite_provider_reopen_filter_and_migration(tmp_path: Path) -> None:
    path = tmp_path / "providers.sqlite"
    p1 = ref("same", provider_id="provider-a")
    p2 = ref("same", provider_id="provider-b")
    with SqliteVectorIndex(path) as index:
        index.upsert(p1, (1.0, 0.0))
        index.upsert(p2, (0.0, 1.0))
        assert index.stats().providers == ("provider-a", "provider-b")

    with SqliteVectorIndex(path) as reopened:
        refs = reopened.list_refs()
        assert refs == tuple(sorted((p1, p2), key=lambda item: item.provider_id or ""))
        assert reopened.search([1.0, 0.0], "clip@1", provider_id="provider-a")[0].ref == p1
        assert reopened.search([0.0, 1.0], "clip@1", provider_id="provider-b")[0].ref == p2
        assert reopened.list_refs(provider_id="provider-b") == (p2,)
        assert reopened.stats().count == 2
        assert reopened.delete(p1) is True
        assert reopened.search([1.0, 0.0], "clip@1", provider_id="provider-a") == ()
        assert reopened.search([0.0, 1.0], "clip@1", provider_id="provider-b")

    # migration старой таблицы без provider_id (object columns есть, PK старый)
    old_path = tmp_path / "old-provider.sqlite"
    conn = sqlite3.connect(old_path)
    conn.execute(
        "CREATE TABLE entries ("
        "archive_id TEXT NOT NULL, model_key TEXT NOT NULL, content_hash TEXT NOT NULL, "
        "source_hash TEXT NOT NULL, dimension INTEGER NOT NULL, dtype TEXT NOT NULL, "
        "normalized INTEGER NOT NULL, producer TEXT NOT NULL, created_at TEXT NOT NULL, "
        "vector BLOB NOT NULL, object_id TEXT, object_kind TEXT, "
        "PRIMARY KEY (archive_id, model_key, content_hash))"
    )
    old_hash = hashlib.sha256(b"old-mounted").hexdigest()
    conn.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "legacy",
            "clip@1",
            old_hash,
            hashlib.sha256(b"src-old-mounted").hexdigest(),
            2,
            "float32",
            0,
            "test",
            NOW.isoformat(),
            __import__("struct").pack("<2f", 1.0, 0.0),
            None,
            None,
        ),
    )
    conn.commit()
    conn.close()

    with SqliteVectorIndex(old_path) as migrated:
        old_refs = migrated.list_refs()
        assert len(old_refs) == 1
        assert old_refs[0].provider_id is None
        assert old_refs[0].content_hash == old_hash
        assert migrated.search([1.0, 0.0], "clip@1")[0].ref == old_refs[0]
        legacy_columns = {
            row[1] for row in migrated._conn.execute("PRAGMA table_info(entries)").fetchall()
        }
        assert "provider_id" in legacy_columns
        with_provider = EmbeddingRef(
            content_hash=old_hash,
            model_key="clip@1",
            dimension=2,
            dtype="float32",
            normalized=False,
            source_hash=hashlib.sha256(b"src-old-mounted").hexdigest(),
            producer="test",
            created_at=NOW,
            archive_id="legacy",
            provider_id="provider-new",
        )
        migrated.upsert(with_provider, (0.0, 1.0))
        assert migrated.stats().count == 2
        assert migrated.search([0.0, 1.0], "clip@1", provider_id="provider-new")[0].ref == (
            with_provider
        )


async def make_storage_with_embeddings(*, tombstone: bool = False) -> MemoryStorage:
    storage = MemoryStorage()
    artifact = make_embedding_artifact((1.0, 0.0))
    assert await storage.put_artifact(artifact) == []
    artifact_ref = ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
        derived_by=DERIVATION,
    )
    live = Entity(
        id=EntityId("live"),
        kind=Kind("doc"),
        provenance=PROVENANCE,
        artifacts={EMBEDDING_ROLE: artifact_ref},
    )
    assert await storage.upsert(live) == []
    if tombstone:
        dead = Entity(
            id=EntityId("dead"),
            kind=Kind("doc"),
            provenance=PROVENANCE,
            artifacts={EMBEDDING_ROLE: artifact_ref},
        )
        dead = replace(dead, deleted_at=NOW)
        assert await storage.upsert(dead) == []
    return storage


async def test_builder_provider_policy_and_tombstone_not_indexed(tmp_path: Path) -> None:
    storage = await make_storage_with_embeddings(tombstone=True)

    result = await rebuild_vector_index_from_storage(storage)
    assert result.stats.count == 1
    assert result.index.list_refs()[0].object_id == "live"
    assert result.index.list_refs()[0].provider_id == "clip"  # fallback derivation.plugin
    assert all(item.object_id != "dead" for item in result.index.list_refs())

    explicit = await rebuild_vector_index_from_storage(storage, provider_id="provider-x")
    assert explicit.stats.count == 1
    assert explicit.index.list_refs()[0].provider_id == "provider-x"

    into_path = tmp_path / "builder-provider.sqlite"
    target = SqliteVectorIndex(into_path)
    try:
        built = await ArtifactVectorIndexBuilder(storage, provider_id="provider-sqlite").build_into(
            target
        )
        assert built.index is target
        assert built.index.list_refs()[0].provider_id == "provider-sqlite"
        assert built.index.list_refs()[0].object_id == "live"
    finally:
        target.close()
    with SqliteVectorIndex(into_path) as reopened:
        refs = reopened.list_refs()
        assert len(refs) == 1
        assert refs[0].provider_id == "provider-sqlite"
        assert (
            reopened.search([1.0, 0.0], "clip@1", provider_id="provider-sqlite")[0].ref == refs[0]
        )
        assert reopened.search([1.0, 0.0], "clip@1", provider_id="other") == ()

    # только tombstone → пустой индекс без ошибки
    dead_only = MemoryStorage()
    artifact = make_embedding_artifact((0.0, 1.0))
    assert await dead_only.put_artifact(artifact) == []
    artifact_ref = ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
        derived_by=DERIVATION,
    )
    dead = Entity(
        id=EntityId("dead-only"),
        kind=Kind("doc"),
        provenance=PROVENANCE,
        artifacts={EMBEDDING_ROLE: artifact_ref},
    )
    assert await dead_only.upsert(replace(dead, deleted_at=NOW)) == []
    dead_result = await rebuild_vector_index_from_storage(dead_only)
    assert dead_result.stats.count == 0
    assert dead_result.index.list_refs() == ()
