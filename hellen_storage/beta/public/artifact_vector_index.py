"""Artifact-backed rebuild ExactVectorIndex из IStorageEngine (ADR-0015).

Source of truth — embedding artifacts в storage. Builder читает inventory
`list_artifacts()` + bytes через `get_artifact()`, достаёт Derivation/role
из entity artifact refs (или ArtifactRef.derived_by), строит EmbeddingRef
через `EmbeddingRef.from_artifact`, декодирует float32 и пересобирает
ExactVectorIndex.

Ошибки corrupt/missing/sparse по умолчанию fail-closed; `on_error="skip"`
явно пропускает их с `warnings.warn(...)` и записью в отчёт.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from hellen_axis.psi.contracts.alpha import ArtifactRef, Derivation

from hellen_storage.beta.public.vector_index import ExactVectorIndex
from hellen_storage.psi.contracts.alpha import (
    DEFAULT_ARCHIVE_ID,
    EmbeddingDType,
    EmbeddingRef,
    IStorageEngine,
    IVectorIndex,
    VectorIndexStats,
    model_key_from_derivation,
    validate_archive_id,
    validate_model_key,
    validate_provider_id,
)
from hellen_storage.psi.contracts.iota import (
    EMBEDDING_MEDIA_TYPE,
    EMBEDDING_ROLE,
    decode_embedding,
)

BuildErrorMode = Literal["raise", "skip"]
_EMBEDDING_MEDIA_PREFIX = "application/vnd.hellen.axis.embedding+"
_UNSET_ARCHIVE = object()
_UNSET_PROVIDER = object()


class VectorIndexBuildError(ValueError):
    """Artifact-backed rebuild не смог построить индекс."""


@dataclass(frozen=True, slots=True)
class VectorIndexBuildResult:
    """Результат rebuild: index + наблюдаемая статистика/отчёт."""

    index: IVectorIndex
    stats: VectorIndexStats
    archive_id: str | None = None
    scanned: int = 0
    indexed: int = 0
    skipped: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def __iter__(self) -> Iterator[IVectorIndex | VectorIndexStats]:
        """Поддержать `index, stats = result`."""
        yield self.index
        yield self.stats

    def __getitem__(self, position: int) -> IVectorIndex | VectorIndexStats:
        if position == 0:
            return self.index
        if position == 1:
            return self.stats
        raise IndexError(position)

    @property
    def skipped_count(self) -> int:
        return len(self.skipped)


@dataclass(frozen=True, slots=True)
class _ArtifactCandidate:
    archive_id: str
    reference: ArtifactRef
    derived_by: Derivation | None
    object_id: str | None = None
    object_kind: str | None = None


def _is_embedding_media_type(media_type: str) -> bool:
    return media_type == EMBEDDING_MEDIA_TYPE or media_type.startswith(_EMBEDDING_MEDIA_PREFIX)


def _is_supported_embedding_media_type(media_type: str) -> bool:
    return media_type == EMBEDDING_MEDIA_TYPE


def _is_embedding_role(role: str) -> bool:
    return role == EMBEDDING_ROLE or role.startswith(f"{EMBEDDING_ROLE}:")


class ArtifactVectorIndexBuilder:
    """Async builder Exact/SQLite vector index из embedding artifacts storage."""

    def __init__(
        self,
        storage: IStorageEngine,
        *,
        model_key: str | None = None,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
        on_error: BuildErrorMode = "raise",
        source_hashes: Mapping[str, str] | None = None,
        provider_id: str | None = None,
    ) -> None:
        self._storage = storage
        self._model_key = validate_model_key(model_key) if model_key is not None else None
        self._archive_id = validate_archive_id(archive_id) if archive_id is not None else None
        self._on_error = _validate_error_mode(on_error)
        self._source_hashes = dict(source_hashes) if source_hashes is not None else {}
        self._provider_id = validate_provider_id(provider_id) if provider_id is not None else None

    async def build(
        self,
        *,
        model_key: str | None = None,
        on_error: BuildErrorMode | None = None,
        archive_id: str | None | object = _UNSET_ARCHIVE,
        provider_id: str | None | object = _UNSET_PROVIDER,
    ) -> VectorIndexBuildResult:
        """Просканировать artifacts и заполнить новый ExactVectorIndex.

        Provider policy: явный `provider_id` (вызов/конструктор) побеждает,
        иначе используется `derivation.plugin`; без derivation — `None`.
        """
        return await self.build_into(
            ExactVectorIndex(),
            model_key=model_key,
            on_error=on_error,
            archive_id=archive_id,
            provider_id=provider_id,
        )

    async def build_into(
        self,
        index: IVectorIndex,
        *,
        model_key: str | None = None,
        on_error: BuildErrorMode | None = None,
        archive_id: str | None | object = _UNSET_ARCHIVE,
        provider_id: str | None | object = _UNSET_PROVIDER,
    ) -> VectorIndexBuildResult:
        """Заполнить переданный index (Exact/SQLite) теми же entries/metadata."""
        if not isinstance(index, IVectorIndex):
            raise TypeError("index must implement IVectorIndex")
        actual_model = validate_model_key(model_key) if model_key is not None else self._model_key
        actual_on_error = _validate_error_mode(on_error) if on_error is not None else self._on_error
        if archive_id is _UNSET_ARCHIVE:
            actual_archive = self._archive_id
        elif archive_id is None:
            actual_archive = None
        elif isinstance(archive_id, str):
            actual_archive = validate_archive_id(archive_id)
        else:
            raise TypeError("archive_id must be a string or None")
        if provider_id is _UNSET_PROVIDER:
            actual_provider = self._provider_id
        elif provider_id is None:
            actual_provider = None
        elif isinstance(provider_id, str):
            actual_provider = validate_provider_id(provider_id)
        else:
            raise TypeError("provider_id must be a string or None")

        artifacts = await self._storage.list_artifacts()
        entity_refs = await self._collect_entity_refs(actual_archive)
        entries: list[tuple[EmbeddingRef, Sequence[float]]] = []
        skipped: list[str] = []
        warning_messages: list[str] = []

        def handle_error(
            content_hash: str, message: str, error: BaseException | None = None
        ) -> None:
            full = f"artifact {content_hash}: {message}"
            if actual_on_error == "raise":
                raise VectorIndexBuildError(full) from error
            warnings.warn(full, RuntimeWarning, stacklevel=3)
            warning_messages.append(full)
            skipped.append(content_hash)

        for artifact_ref in artifacts:
            if not _is_embedding_media_type(artifact_ref.media_type):
                skipped.append(artifact_ref.content_hash)
                continue
            if not _is_supported_embedding_media_type(artifact_ref.media_type):
                handle_error(
                    artifact_ref.content_hash,
                    f"unsupported embedding media type {artifact_ref.media_type!r} (sparse?)",
                )
                continue

            candidates = self._metadata_candidates(artifact_ref, entity_refs, actual_archive)
            if not candidates:
                # Нет visible entity/derivation в scope (tombstone/другой архив).
                skipped.append(artifact_ref.content_hash)
                continue

            artifact = await self._storage.get_artifact(artifact_ref.content_hash)
            if artifact is None:
                handle_error(
                    artifact_ref.content_hash,
                    "artifact bytes are missing (adopted/foreign reference?)",
                )
                continue
            if artifact.media_type != artifact_ref.media_type:
                handle_error(
                    artifact_ref.content_hash,
                    f"media type mismatch: inventory {artifact_ref.media_type!r}, "
                    f"bytes {artifact.media_type!r}",
                )
                continue

            for candidate in candidates:
                if actual_archive is not None and candidate.archive_id != actual_archive:
                    continue
                derived_model = model_key_from_derivation(candidate.derived_by)
                if actual_model is not None and derived_model != actual_model:
                    skipped.append(artifact_ref.content_hash)
                    continue
                try:
                    resolved_provider = (
                        actual_provider
                        if actual_provider is not None
                        else (
                            candidate.derived_by.plugin
                            if candidate.derived_by is not None
                            else None
                        )
                    )
                    embedding_ref = EmbeddingRef.from_artifact(
                        artifact,
                        candidate.derived_by,
                        source_hash=self._source_hashes.get(artifact_ref.content_hash),
                        dtype=EmbeddingDType.FLOAT32,
                        archive_id=candidate.archive_id,
                        object_id=candidate.object_id,
                        object_kind=candidate.object_kind,
                        provider_id=resolved_provider,
                    )
                    vector = decode_embedding(artifact.data)
                except (TypeError, ValueError) as error:
                    handle_error(
                        artifact_ref.content_hash,
                        f"corrupt/unsupported embedding: {error}",
                        error,
                    )
                    continue
                entries.append((embedding_ref, vector))

        try:
            index.rebuild(entries)
        except (TypeError, ValueError) as error:
            raise VectorIndexBuildError(f"cannot build vector index: {error}") from error
        stats = index.stats(archive_id=actual_archive)
        return VectorIndexBuildResult(
            index=index,
            stats=stats,
            archive_id=actual_archive,
            scanned=len(artifacts),
            indexed=stats.count,
            skipped=tuple(skipped),
            warnings=tuple(warning_messages),
        )

    async def rebuild_into(
        self,
        index: IVectorIndex,
        *,
        model_key: str | None = None,
        on_error: BuildErrorMode | None = None,
        archive_id: str | None | object = _UNSET_ARCHIVE,
        provider_id: str | None | object = _UNSET_PROVIDER,
    ) -> VectorIndexBuildResult:
        """Алиас `build_into`."""
        return await self.build_into(
            index,
            model_key=model_key,
            on_error=on_error,
            archive_id=archive_id,
            provider_id=provider_id,
        )

    async def rebuild(
        self,
        *,
        model_key: str | None = None,
        on_error: BuildErrorMode | None = None,
        archive_id: str | None | object = _UNSET_ARCHIVE,
        provider_id: str | None | object = _UNSET_PROVIDER,
    ) -> VectorIndexBuildResult:
        """Алиас `build()` для вызывающих, которым важен rebuild."""
        return await self.build(
            model_key=model_key,
            on_error=on_error,
            archive_id=archive_id,
            provider_id=provider_id,
        )

    async def _collect_entity_refs(
        self, archive_id: str | None
    ) -> dict[str, tuple[tuple[str, str, str, ArtifactRef], ...]]:
        """Найти embedding ArtifactRef'ы с ролью и object metadata в archive scope."""
        entities = await self._storage.list_entities(include_deleted=False, archive_id=archive_id)
        by_hash: dict[str, list[tuple[str, str, str, ArtifactRef]]] = {}
        for entity in entities:
            for role, reference in entity.artifacts.items():
                if not _is_embedding_role(role):
                    continue
                if not _is_embedding_media_type(reference.media_type):
                    continue
                item = (
                    entity.archive_id,
                    str(entity.id),
                    str(entity.kind),
                    reference,
                )
                bucket = by_hash.setdefault(reference.content_hash, [])
                if item not in bucket:
                    bucket.append(item)
        return {content_hash: tuple(items) for content_hash, items in by_hash.items()}

    def _metadata_candidates(
        self,
        artifact_ref: ArtifactRef,
        entity_refs: Mapping[str, tuple[tuple[str, str, str, ArtifactRef], ...]],
        archive_id: str | None,
    ) -> tuple[_ArtifactCandidate, ...]:
        candidates: list[_ArtifactCandidate] = []
        seen: set[tuple[object, ...]] = set()

        def add(
            candidate_archive: str,
            reference: ArtifactRef,
            *,
            object_id: str | None = None,
            object_kind: str | None = None,
        ) -> None:
            derivation = reference.derived_by
            key = (
                candidate_archive,
                object_id,
                object_kind,
                reference.content_hash,
                reference.media_type,
                reference.size,
                None
                if derivation is None
                else (derivation.plugin, derivation.version, derivation.at),
            )
            if key in seen:
                return
            seen.add(key)
            candidates.append(
                _ArtifactCandidate(
                    archive_id=candidate_archive,
                    reference=reference,
                    derived_by=derivation,
                    object_id=object_id,
                    object_kind=object_kind,
                )
            )

        if artifact_ref.derived_by is not None:
            add(
                archive_id if archive_id is not None else DEFAULT_ARCHIVE_ID,
                artifact_ref,
            )
        for candidate_archive, object_id, object_kind, entity_ref in entity_refs.get(
            artifact_ref.content_hash, ()
        ):
            if archive_id is not None and candidate_archive != archive_id:
                continue
            add(
                candidate_archive,
                entity_ref,
                object_id=object_id,
                object_kind=object_kind,
            )
        return tuple(
            sorted(
                candidates,
                key=lambda item: (
                    item.archive_id,
                    item.object_id or "",
                    item.object_kind or "",
                    item.reference.content_hash,
                    item.reference.size,
                ),
            )
        )


def _validate_error_mode(value: str) -> BuildErrorMode:
    if value == "raise":
        return "raise"
    if value == "skip":
        return "skip"
    raise ValueError("on_error must be 'raise' or 'skip'")


async def rebuild_vector_index_from_storage(
    storage: IStorageEngine,
    *,
    model_key: str | None = None,
    archive_id: str | None = DEFAULT_ARCHIVE_ID,
    on_error: BuildErrorMode = "raise",
    source_hashes: Mapping[str, str] | None = None,
    provider_id: str | None = None,
) -> VectorIndexBuildResult:
    """Async helper: пересобрать ExactVectorIndex из artifacts storage."""
    return await ArtifactVectorIndexBuilder(
        storage,
        model_key=model_key,
        archive_id=archive_id,
        on_error=on_error,
        source_hashes=source_hashes,
        provider_id=provider_id,
    ).build()


#: Альтернативное имя для вызывающих, которым важен глагол build.
build_vector_index_from_storage = rebuild_vector_index_from_storage


__all__ = [
    "ArtifactVectorIndexBuilder",
    "BuildErrorMode",
    "VectorIndexBuildError",
    "VectorIndexBuildResult",
    "build_vector_index_from_storage",
    "rebuild_vector_index_from_storage",
]
