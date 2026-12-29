"""tau/beta: ArtifactVectorIndexBuilder.build_into SQLite persistence/parity."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hellen_axis.psi.contracts.alpha import (
    Actor,
    Artifact,
    ArtifactRef,
    Derivation,
    Entity,
    EntityId,
    Kind,
    Provenance,
    make_artifact,
)

from hellen_storage.delta.public.memory import MemoryStorage
from hellen_storage.iota.public.embeddings import (
    EMBEDDING_MEDIA_TYPE,
    EMBEDDING_ROLE,
    make_embedding_artifact,
)
from hellen_storage.psi.contracts.beta import (
    ArtifactVectorIndexBuilder,
    ExactVectorIndex,
    SqliteVectorIndex,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
PROVENANCE = Provenance(actor=Actor.USER, source="test", at=NOW)
DERIVATION = Derivation(plugin="clip", version="1", at=NOW)


async def add_embedding(
    storage: MemoryStorage,
    entity_id: str,
    *,
    archive_id: str = "legacy",
    values: tuple[float, ...] = (1.0, 0.0),
) -> ArtifactRef:
    artifact = make_embedding_artifact(values)
    assert await storage.put_artifact(artifact) == []
    reference = ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
        derived_by=DERIVATION,
    )
    entity = Entity(
        id=EntityId(entity_id),
        kind=Kind("edit"),
        archive_id=archive_id,
        provenance=PROVENANCE,
        artifacts={EMBEDDING_ROLE: reference},
    )
    assert await storage.upsert(entity) == []
    return reference


async def add_bad_artifact(
    storage: MemoryStorage,
    entity_id: str,
    artifact: Artifact,
) -> None:
    assert await storage.put_artifact(artifact) == []
    reference = ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
        derived_by=DERIVATION,
    )
    entity = Entity(
        id=EntityId(entity_id),
        kind=Kind("edit"),
        provenance=PROVENANCE,
        artifacts={EMBEDDING_ROLE: reference},
    )
    assert await storage.upsert(entity) == []


async def test_build_into_sqlite_persistence_reopen_and_archive_scope(tmp_path: Path) -> None:
    storage = MemoryStorage()
    await add_embedding(storage, "same", archive_id="legacy")
    await add_embedding(storage, "same", archive_id="archive-a")

    path = tmp_path / "legacy.sqlite"
    target = SqliteVectorIndex(path)
    result = await ArtifactVectorIndexBuilder(storage).build_into(target)
    assert result.index is target
    assert result.archive_id == "legacy"
    assert result.stats.count == 1
    assert result.stats.archives == ("legacy",)
    assert result.index.list_refs()[0].archive_id == "legacy"
    assert result.index.list_refs()[0].object_id == "same"
    assert result.index.list_refs()[0].object_kind == "edit"
    target.close()

    reopened: Any = SqliteVectorIndex(path)
    try:
        refs = reopened.list_refs()
        assert [ref.archive_id for ref in refs] == ["legacy"]
        assert reopened.search([1.0, 0.0], "clip@1")[0].ref == refs[0]
        assert refs[0].object_id == "same"
        assert refs[0].object_kind == "edit"
        assert reopened.search([1.0, 0.0], "clip@1", archive_id="archive-a") == ()
    finally:
        reopened.close()

    all_path = tmp_path / "all.sqlite"
    all_target = SqliteVectorIndex(all_path)
    try:
        all_result = await ArtifactVectorIndexBuilder(storage, archive_id=None).build_into(
            all_target
        )
        assert all_result.archive_id is None
        assert all_result.stats.count == 2
        assert all_result.stats.archives == ("archive-a", "legacy")
        assert [
            hit.ref.archive_id
            for hit in all_result.index.search([1.0, 0.0], "clip@1", archive_id=None)
        ] == ["archive-a", "legacy"]
    finally:
        all_target.close()

    alias_target = SqliteVectorIndex(tmp_path / "alias.sqlite")
    try:
        alias_result = await ArtifactVectorIndexBuilder(storage).rebuild_into(alias_target)
        assert alias_result.index is alias_target
        assert alias_result.stats.count == 1
    finally:
        alias_target.close()


async def test_build_into_parity_with_exact_skip_and_corrupt(tmp_path: Path) -> None:
    storage = MemoryStorage()
    await add_embedding(storage, "good")
    await add_bad_artifact(storage, "corrupt", make_artifact(b"bad", EMBEDDING_MEDIA_TYPE))
    await add_bad_artifact(
        storage,
        "sparse",
        make_artifact(b"sparse", "application/vnd.hellen.axis.embedding+sparse"),
    )

    builder = ArtifactVectorIndexBuilder(storage, on_error="skip")
    with pytest.warns(RuntimeWarning):
        exact_result = await builder.build()
    assert isinstance(exact_result.index, ExactVectorIndex)

    sqlite_target = SqliteVectorIndex(tmp_path / "skip.sqlite")
    try:
        with pytest.warns(RuntimeWarning):
            sqlite_result = await builder.build_into(sqlite_target)
        assert sqlite_result.index is sqlite_target
        assert sqlite_result.archive_id == exact_result.archive_id
        assert sqlite_result.stats == exact_result.stats
        assert sqlite_result.scanned == exact_result.scanned
        assert sqlite_result.indexed == exact_result.indexed
        assert sqlite_result.skipped == exact_result.skipped
        assert sqlite_result.warnings == exact_result.warnings
        assert sqlite_result.index.list_refs() == exact_result.index.list_refs()
        assert sqlite_result.index.search([1.0, 0.0], "clip@1")[0].ref == (
            exact_result.index.search([1.0, 0.0], "clip@1")[0].ref
        )
    finally:
        sqlite_target.close()
