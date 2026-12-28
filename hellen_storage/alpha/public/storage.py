"""Storage contract: абстрактный порт физического хранения.

Порт использует DTO модели из `hellen-axis` и не знает конкретный backend.
Реализации живут в `delta`; на время extraction есть compatibility adapter
к существующему `hellen_axis.IStorageEngine`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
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
    ReferenceLink,
    SimilarHit,
    StorageCapability,
    StorageSchema,
)


class IStorageEngine(ABC):
    """Порт бэкенда хранения объектов в пространстве осей."""

    @abstractmethod
    async def get_schema(self) -> StorageSchema: ...

    @abstractmethod
    async def set_schema(self, schema: StorageSchema) -> list[DomainError]: ...

    @abstractmethod
    async def add_axis(self, axis: AxisDefinition) -> list[DomainError]: ...

    @abstractmethod
    async def upsert(
        self, entity: Entity, *, expected_rev: int | None = None
    ) -> list[DomainError]: ...

    @abstractmethod
    async def bulk_upsert(self, entities: Sequence[Entity]) -> list[DomainError]: ...

    @abstractmethod
    async def get(
        self, entity_id: EntityId, archive_id: str = DEFAULT_ARCHIVE_ID
    ) -> Entity | None: ...

    @abstractmethod
    async def fetch_many(
        self, ids: Sequence[EntityId], archive_id: str = DEFAULT_ARCHIVE_ID
    ) -> tuple[Entity, ...]: ...

    @abstractmethod
    async def delete(self, entity_id: EntityId, archive_id: str = DEFAULT_ARCHIVE_ID) -> bool: ...

    @abstractmethod
    async def exists(self, entity_id: EntityId, archive_id: str = DEFAULT_ARCHIVE_ID) -> bool: ...

    @abstractmethod
    async def query(self, query: Query, *, archive_id: str | None = None) -> QueryResult: ...

    @abstractmethod
    async def count(self, archive_id: str | None = DEFAULT_ARCHIVE_ID) -> int: ...

    @abstractmethod
    async def list_entities(
        self, include_deleted: bool = False, archive_id: str | None = DEFAULT_ARCHIVE_ID
    ) -> tuple[Entity, ...]: ...

    @abstractmethod
    async def put_artifact(self, artifact: Artifact) -> list[DomainError]: ...

    @abstractmethod
    async def adopt_artifact(self, reference: ArtifactRef) -> list[DomainError]: ...

    @abstractmethod
    async def put_artifact_stream(
        self,
        stream: BinaryIO,
        media_type: str,
        *,
        size: int | None = None,
    ) -> ArtifactWrite: ...

    @abstractmethod
    async def open_artifact(self, content_hash: str) -> BinaryIO | None: ...

    @abstractmethod
    async def get_artifact(self, content_hash: str) -> Artifact | None: ...

    @abstractmethod
    async def list_artifacts(self) -> tuple[ArtifactRef, ...]: ...

    @abstractmethod
    async def delete_artifact(self, content_hash: str) -> list[DomainError]: ...

    @abstractmethod
    def capabilities(self) -> frozenset[StorageCapability]: ...


class IReferenceIndex(ABC):
    """Обратный индекс ссылок."""

    @abstractmethod
    async def references_to(
        self,
        entity_id: EntityId,
        axes: Sequence[str] | None = None,
        *,
        include_deleted: bool = False,
        archive_id: str = DEFAULT_ARCHIVE_ID,
    ) -> tuple[ReferenceLink, ...]: ...


class ISimilarityIndex(ABC):
    """Поиск по близости."""

    @abstractmethod
    async def similar_to(
        self,
        vector: Sequence[float],
        *,
        model: str,
        k: int = 10,
        min_score: float | None = None,
        where: Query | None = None,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
    ) -> tuple[SimilarHit, ...]: ...


class IEntitySource(ABC):
    """Копирующий источник объектов."""

    @abstractmethod
    def describe(self) -> str: ...

    @abstractmethod
    def scan(self) -> AsyncIterator[Entity]: ...


class IProvider(ABC):
    """Живой read-only источник объектов."""

    @abstractmethod
    def describe(self) -> str: ...

    @abstractmethod
    def capabilities(self) -> frozenset[StorageCapability]: ...

    @abstractmethod
    async def get_schema(self) -> StorageSchema: ...

    @abstractmethod
    async def get(self, entity_id: EntityId) -> Entity | None: ...

    @abstractmethod
    async def fetch_many(self, ids: Sequence[EntityId]) -> tuple[Entity, ...]: ...

    @abstractmethod
    async def query(self, query: Query) -> QueryResult: ...


__all__ = [
    "IEntitySource",
    "IProvider",
    "IReferenceIndex",
    "ISimilarityIndex",
    "IStorageEngine",
]
