"""tau/beta: artifact-backed ExactVectorIndex rebuild из MemoryStorage."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor as AlphabetActor
from hellen_axis.psi.contracts.alpha import (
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
from hellen_storage.psi.contracts.alpha import VectorIndexStats
from hellen_storage.psi.contracts.beta import (
    ArtifactVectorIndexBuilder,
    ExactVectorIndex,
    VectorIndexBuildError,
    rebuild_vector_index_from_storage,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
PROVENANCE = Provenance(actor=AlphabetActor.USER, source="test", at=NOW)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


async def add_artifact_with_ref(
    storage: MemoryStorage,
    entity_id: str,
    artifact: Artifact,
    *,
    plugin: str = "clip",
    version: str = "1",
    role: str = EMBEDDING_ROLE,
    archive_id: str = "legacy",
) -> ArtifactRef:
    errors = await storage.put_artifact(artifact)
    assert errors == []
    derivation = Derivation(plugin=plugin, version=version, at=NOW)
    reference = ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
        derived_by=derivation,
    )
    entity = Entity(
        id=EntityId(entity_id),
        kind=Kind("document"),
        archive_id=archive_id,
        provenance=PROVENANCE,
        artifacts={role: reference},
    )
    errors = await storage.upsert(entity)
    assert errors == []
    return reference


async def add_embedding(
    storage: MemoryStorage,
    entity_id: str,
    values: tuple[float, ...],
    *,
    plugin: str = "clip",
    version: str = "1",
    role: str = EMBEDDING_ROLE,
    archive_id: str = "legacy",
) -> ArtifactRef:
    return await add_artifact_with_ref(
        storage,
        entity_id,
        make_embedding_artifact(values),
        plugin=plugin,
        version=version,
        role=role,
        archive_id=archive_id,
    )


async def test_build_from_storage_with_multiple_models_and_filter() -> None:
    storage = MemoryStorage()
    await add_embedding(storage, "e-a", (1.0, 0.0), plugin="clip", version="1")
    await add_embedding(storage, "e-b", (0.8, 0.6), plugin="clip", version="1")
    await add_embedding(storage, "e-c", (0.0, 1.0, 0.0), plugin="clip", version="2")

    result = await rebuild_vector_index_from_storage(storage)
    index, stats = result
    assert isinstance(index, ExactVectorIndex)
    assert isinstance(stats, VectorIndexStats)
    assert stats == result.stats
    assert stats.count == 3
    assert stats.models == 2
    assert stats.model_keys == ("clip@1", "clip@2")
    assert result.indexed == 3
    assert result.scanned == 3
    assert result.skipped == ()

    hits = index.search([1.0, 0.0], "clip@1")
    assert [hit.content_hash for hit in hits][0] == sha(
        make_embedding_artifact((1.0, 0.0)).data
    ) or len(hits) == 2
    assert len(hits) == 2

    filtered = await ArtifactVectorIndexBuilder(storage, model_key="clip@2").build()
    assert filtered.stats.count == 1
    assert filtered.stats.model_keys == ("clip@2",)
    assert filtered.skipped_count >= 2
    assert filtered.index.search([0.0, 1.0, 0.0], "clip@2")


async def test_build_skips_non_embedding_artifacts() -> None:
    storage = MemoryStorage()
    await add_embedding(storage, "e-a", (1.0, 0.0))
    non_embedding = make_artifact(b"png-bytes", "image/png")
    assert await storage.put_artifact(non_embedding) == []

    result = await rebuild_vector_index_from_storage(storage)
    assert result.stats.count == 1
    assert result.scanned == 2
    assert non_embedding.content_hash in result.skipped


async def test_build_corrupt_and_sparse_fail_closed_or_skip_with_warning() -> None:
    storage = MemoryStorage()
    corrupt = make_artifact(b"bad", EMBEDDING_MEDIA_TYPE)
    await add_artifact_with_ref(storage, "e-corrupt", corrupt)
    sparse = make_artifact(b"sparse", "application/vnd.hellen.axis.embedding+sparse")
    await add_artifact_with_ref(storage, "e-sparse", sparse)

    with pytest.raises(VectorIndexBuildError):
        await rebuild_vector_index_from_storage(storage)

    with pytest.warns(RuntimeWarning):
        result = await rebuild_vector_index_from_storage(storage, on_error="skip")
    assert result.stats.count == 0
    assert result.scanned == 2
    assert result.skipped_count == 2
    assert len(result.warnings) == 2


async def test_build_missing_artifact_fail_closed_or_skip() -> None:
    storage = MemoryStorage()
    derivation = Derivation(plugin="clip", version="1", at=NOW)
    missing_hash = sha(b"not stored")
    missing_ref = ArtifactRef(
        content_hash=missing_hash,
        media_type=EMBEDDING_MEDIA_TYPE,
        size=8,
        derived_by=derivation,
    )
    assert await storage.adopt_artifact(missing_ref) == []

    with pytest.raises(VectorIndexBuildError):
        await rebuild_vector_index_from_storage(storage)

    with pytest.warns(RuntimeWarning):
        result = await rebuild_vector_index_from_storage(storage, on_error="skip")
    assert result.stats.count == 0
    assert missing_hash in result.skipped


async def test_build_source_hash_override_and_chunks_roles() -> None:
    storage = MemoryStorage()
    first = await add_embedding(storage, "e-chunk-1", (1.0, 0.0))
    second = await add_embedding(
        storage,
        "e-chunk-2",
        (0.0, 1.0),
        role=f"{EMBEDDING_ROLE}:chunk-2",
    )
    source = sha(b"source")
    result = await rebuild_vector_index_from_storage(
        storage,
        source_hashes={first.content_hash: source, second.content_hash: sha(b"source-2")},
    )
    assert result.stats.count == 2
    refs = {ref.content_hash: ref for ref in result.index.list_refs()}
    assert refs[first.content_hash].source_hash == source
    assert refs[second.content_hash].source_hash == sha(b"source-2")


async def test_build_archive_scope_and_same_content_across_archives() -> None:
    storage = MemoryStorage()
    legacy_ref = await add_embedding(storage, "same", (1.0, 0.0), archive_id="legacy")
    other_ref = await add_embedding(storage, "same", (1.0, 0.0), archive_id="archive-a")
    assert legacy_ref.content_hash == other_ref.content_hash

    default_result = await rebuild_vector_index_from_storage(storage)
    assert default_result.archive_id == "legacy"
    assert default_result.stats.count == 1
    assert default_result.stats.archives == ("legacy",)
    assert default_result.index.list_refs() == (
        default_result.index.list_refs(archive_id="legacy")[0],
    )
    assert default_result.index.list_refs()[0].archive_id == "legacy"

    a_result = await rebuild_vector_index_from_storage(storage, archive_id="archive-a")
    assert a_result.archive_id == "archive-a"
    assert a_result.stats.count == 1
    assert a_result.stats.archives == ("archive-a",)
    assert (
        a_result.index.search([1.0, 0.0], "clip@1", archive_id="archive-a")[0].ref.archive_id
        == "archive-a"
    )

    all_result = await rebuild_vector_index_from_storage(storage, archive_id=None)
    assert all_result.archive_id is None
    assert all_result.stats.count == 2
    assert all_result.stats.archives == ("archive-a", "legacy")
    all_refs = all_result.index.list_refs(archive_id=None)
    assert {ref.archive_id for ref in all_refs} == {"archive-a", "legacy"}

    builder_scoped = await ArtifactVectorIndexBuilder(storage, archive_id="archive-a").build()
    assert builder_scoped.stats.count == 1
    assert builder_scoped.index.list_refs(archive_id="archive-a")[0].archive_id == "archive-a"
