"""Compatibility adapter: новый storage port поверх старого hellen-axis.

Этот адаптер нужен только на время extraction. После переноса физических
реализаций в `hellen-storage` он станет legacy-мостом.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import BinaryIO

from hellen_axis.psi.contracts.alpha import (
    DEFAULT_ARCHIVE_ID,
    Artifact,
    ArtifactRef,
    ArtifactWrite,
    AxisDefinition,
    DomainError,
    Entity,
    EntityId,
    Query,
    QueryResult,
    SimilarHit,
    StorageCapability,
    StorageSchema,
)
from hellen_axis.psi.contracts.delta import (
    ISimilarityIndex as AxisSimilarityIndex,
)
from hellen_axis.psi.contracts.delta import IStorageEngine as AxisStorageEngine

from hellen_storage.delta.public.errors import UnsupportedCapabilityError
from hellen_storage.psi.contracts.alpha import (
    ISimilarityIndex,
    IStorageEngine,
)


class AxisStorageAdapter(IStorageEngine, AxisStorageEngine, ISimilarityIndex, AxisSimilarityIndex):
    """Реализует новый порт через legacy `hellen_axis.IStorageEngine`."""

    def __init__(self, legacy: AxisStorageEngine) -> None:
        self._legacy = legacy

    async def get_schema(self) -> StorageSchema:
        return await self._legacy.get_schema()

    async def set_schema(self, schema: StorageSchema) -> list[DomainError]:
        return await self._legacy.set_schema(schema)

    async def add_axis(self, axis: AxisDefinition) -> list[DomainError]:
        return await self._legacy.add_axis(axis)

    async def upsert(self, entity: Entity, *, expected_rev: int | None = None) -> list[DomainError]:
        return await self._legacy.upsert(entity, expected_rev=expected_rev)

    async def bulk_upsert(self, entities: Sequence[Entity]) -> list[DomainError]:
        return await self._legacy.bulk_upsert(entities)

    async def get(self, entity_id: EntityId, archive_id: str = DEFAULT_ARCHIVE_ID) -> Entity | None:
        return await self._legacy.get(entity_id, archive_id=archive_id)

    async def fetch_many(
        self, ids: Sequence[EntityId], archive_id: str = DEFAULT_ARCHIVE_ID
    ) -> tuple[Entity, ...]:
        return await self._legacy.fetch_many(ids, archive_id=archive_id)

    async def delete(self, entity_id: EntityId, archive_id: str = DEFAULT_ARCHIVE_ID) -> bool:
        return await self._legacy.delete(entity_id, archive_id=archive_id)

    async def exists(self, entity_id: EntityId, archive_id: str = DEFAULT_ARCHIVE_ID) -> bool:
        return await self._legacy.exists(entity_id, archive_id=archive_id)

    async def query(self, query: Query, *, archive_id: str | None = None) -> QueryResult:
        return await self._legacy.query(query, archive_id=archive_id)

    async def count(self, archive_id: str | None = DEFAULT_ARCHIVE_ID) -> int:
        return await self._legacy.count(archive_id=archive_id)

    async def list_entities(
        self, include_deleted: bool = False, archive_id: str | None = DEFAULT_ARCHIVE_ID
    ) -> tuple[Entity, ...]:
        return await self._legacy.list_entities(
            include_deleted=include_deleted, archive_id=archive_id
        )

    async def similar_to(
        self,
        vector: Sequence[float],
        *,
        model: str,
        k: int = 10,
        min_score: float | None = None,
        where: Query | None = None,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
    ) -> tuple[SimilarHit, ...]:
        if not isinstance(self._legacy, AxisSimilarityIndex):
            raise UnsupportedCapabilityError(StorageCapability.SIMILARITY_SEARCH)
        return await self._legacy.similar_to(
            vector,
            model=model,
            k=k,
            min_score=min_score,
            where=where,
            archive_id=archive_id,
        )

    async def put_artifact(self, artifact: Artifact) -> list[DomainError]:
        return await self._legacy.put_artifact(artifact)

    async def adopt_artifact(self, reference: ArtifactRef) -> list[DomainError]:
        return await self._legacy.adopt_artifact(reference)

    async def put_artifact_stream(
        self,
        stream: BinaryIO,
        media_type: str,
        *,
        size: int | None = None,
    ) -> ArtifactWrite:
        return await self._legacy.put_artifact_stream(stream, media_type, size=size)

    async def open_artifact(self, content_hash: str) -> BinaryIO | None:
        return await self._legacy.open_artifact(content_hash)

    async def get_artifact(self, content_hash: str) -> Artifact | None:
        return await self._legacy.get_artifact(content_hash)

    async def list_artifacts(self) -> tuple[ArtifactRef, ...]:
        return await self._legacy.list_artifacts()

    async def delete_artifact(self, content_hash: str) -> list[DomainError]:
        return await self._legacy.delete_artifact(content_hash)

    def capabilities(self) -> frozenset[StorageCapability]:
        return self._legacy.capabilities()


__all__ = ["AxisStorageAdapter"]
