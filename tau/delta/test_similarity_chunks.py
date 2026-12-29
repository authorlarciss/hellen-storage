"""tau/delta: similar_to учитывает embedding и embedding:* chunks."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hellen_axis.psi.contracts.alpha import (
    Actor,
    ArtifactRef,
    Derivation,
    Entity,
    EntityId,
    Kind,
    Provenance,
    SimilarHit,
)

from hellen_storage.iota.public.embeddings import EMBEDDING_ROLE, make_embedding_artifact
from hellen_storage.psi.contracts.delta import StorageResolver

NOW = datetime(2026, 1, 1, tzinfo=UTC)
PROVENANCE = Provenance(actor=Actor.USER, source="test", at=NOW)
DERIVATION = Derivation(plugin="chunk-embedder", version="1", at=NOW)
MODEL = "chunk-embedder@1"


def make_store(kind: str, tmp_path: Path) -> Any:
    resolver = StorageResolver()
    if kind == "memory":
        return resolver.make_memory_storage()
    if kind == "json":
        return resolver.make_json_storage(tmp_path / "json")
    return resolver.make_sqlite_storage(tmp_path / "sqlite.db")


async def add_embedding(
    storage: Any,
    entity_id: str,
    values: tuple[float, ...],
    *,
    role: str = EMBEDDING_ROLE,
    derivation: Derivation = DERIVATION,
) -> None:
    artifact = make_embedding_artifact(values)
    assert await storage.put_artifact(artifact) == []
    reference = ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
        derived_by=derivation,
    )
    existing = await storage.get(EntityId(entity_id))
    if existing is None:
        base = Entity(
            id=EntityId(entity_id),
            kind=Kind("edit"),
            provenance=PROVENANCE,
        )
    else:
        base = existing
    updated = replace(base, artifacts={**base.artifacts, role: reference})
    assert await storage.upsert(updated) == []


@pytest.fixture(params=["memory", "json", "sqlite"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    return make_store(request.param, tmp_path)


async def test_chunks_exact_and_different_models(store: Any) -> None:
    try:
        await add_embedding(store, "one", (0.0, 1.0))
        await add_embedding(store, "one", (1.0, 0.0), role=f"{EMBEDDING_ROLE}:chunk-1")
        await add_embedding(store, "two", (0.6, 0.8), role=f"{EMBEDDING_ROLE}:chunk-a")
        await add_embedding(store, "two", (0.0, 1.0), role=f"{EMBEDDING_ROLE}:chunk-b")
        other = Derivation(plugin="other-embedder", version="1", at=NOW)
        await add_embedding(
            store, "other", (1.0, 0.0), role=f"{EMBEDDING_ROLE}:x", derivation=other
        )
        await add_embedding(store, "other", (0.0, 1.0))
        no_embedding = Entity(
            id=EntityId("none"),
            kind=Kind("edit"),
            provenance=PROVENANCE,
        )
        assert await store.upsert(no_embedding) == []

        hits = await store.similar_to([1.0, 0.0], model=MODEL)
        assert [hit.id for hit in hits] == [EntityId("one"), EntityId("two"), EntityId("other")]
        assert hits[0].score == pytest.approx(1.0)
        assert hits[1].score == pytest.approx(0.6)
        # other имеет matching exact embedding (0,1), другой model chunk проигнорирован.
        assert hits[2].score == pytest.approx(0.0)
        assert len([hit for hit in hits if hit.id == EntityId("one")]) == 1
        assert await store.similar_to([1.0, 0.0], model="other-embedder@1") == (
            SimilarHit(id=EntityId("other"), score=1.0),
        )
    finally:
        if hasattr(store, "close"):
            store.close()


async def test_chunk_source_dimension_and_zero_fail_closed(store: Any) -> None:
    try:
        await add_embedding(store, "bad-dim", (1.0, 0.0, 0.0), role=f"{EMBEDDING_ROLE}:chunk")
        with pytest.raises(ValueError):
            await store.similar_to([1.0, 0.0], model=MODEL)

        await add_embedding(store, "bad-zero", (0.0, 0.0), role=f"{EMBEDDING_ROLE}:chunk")
        # Первый entity всё ещё ломает сравнение; убираем его, чтобы проверить zero.
        assert await store.delete(EntityId("bad-dim")) is True
        with pytest.raises(ValueError):
            await store.similar_to([1.0, 0.0], model=MODEL)
    finally:
        if hasattr(store, "close"):
            store.close()
