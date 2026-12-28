"""tau/delta: archive-scoped similar_to в storage backend'ах."""

from __future__ import annotations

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
    Query,
    SimilarHit,
)

from hellen_storage.iota.public.embeddings import EMBEDDING_ROLE, make_embedding_artifact
from hellen_storage.psi.contracts.delta import StorageResolver

NOW = datetime(2026, 1, 1, tzinfo=UTC)
PROVENANCE = Provenance(actor=Actor.USER, source="test", at=NOW)
DERIVATION = Derivation(plugin="archive-embedder", version="1", at=NOW)
MODEL = "archive-embedder@1"


async def embed(storage: Any, archive_id: str) -> None:
    artifact = make_embedding_artifact((1.0, 0.0))
    assert await storage.put_artifact(artifact) == []
    reference = ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
        derived_by=DERIVATION,
    )
    entity = Entity(
        id=EntityId("same"),
        kind=Kind("edit"),
        archive_id=archive_id,
        provenance=PROVENANCE,
        artifacts={EMBEDDING_ROLE: reference},
    )
    assert await storage.upsert(entity) == []


@pytest.fixture(params=["memory", "json", "sqlite"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    resolver = StorageResolver()
    if request.param == "memory":
        return resolver.make_memory_storage()
    if request.param == "json":
        return resolver.make_json_storage(tmp_path / "json")
    return resolver.make_sqlite_storage(tmp_path / "sqlite.db")


async def test_similar_to_archive_scope(store: Any) -> None:
    try:
        await embed(store, "legacy")
        await embed(store, "archive-a")

        default = await store.similar_to([1.0, 0.0], model=MODEL)
        assert [(hit.id, hit.archive_id) for hit in default] == [(EntityId("same"), "legacy")]
        assert isinstance(default[0], SimilarHit)

        scoped = await store.similar_to([1.0, 0.0], model=MODEL, archive_id="archive-a")
        assert [(hit.id, hit.archive_id) for hit in scoped] == [(EntityId("same"), "archive-a")]

        all_hits = await store.similar_to([1.0, 0.0], model=MODEL, archive_id=None)
        assert [(hit.id, hit.archive_id) for hit in all_hits] == [
            (EntityId("same"), "archive-a"),
            (EntityId("same"), "legacy"),
        ]
        assert (
            await store.similar_to(
                [1.0, 0.0],
                model=MODEL,
                archive_id="archive-a",
                where=Query(archive_id="archive-b"),
            )
            == ()
        )
    finally:
        if hasattr(store, "close"):
            store.close()
