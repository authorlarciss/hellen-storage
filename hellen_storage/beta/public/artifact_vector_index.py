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
    EmbeddingDType,
    EmbeddingRef,
    IStorageEngine,
    VectorIndexStats,
    model_key_from_derivation,
    validate_model_key,
)
from hellen_storage.psi.contracts.iota import (
    EMBEDDING_MEDIA_TYPE,
    EMBEDDING_ROLE,
    decode_embedding,
)

BuildErrorMode = Literal["raise", "skip"]
_EMBEDDING_MEDIA_PREFIX = "application/vnd.hellen.axis.embedding+"


class VectorIndexBuildError(ValueError):
    """Artifact-backed rebuild не смог построить индекс."""


@dataclass(frozen=True, slots=True)
class VectorIndexBuildResult:
    """Результат rebuild: index + наблюдаемая статистика/отчёт."""

    index: ExactVectorIndex
    stats: VectorIndexStats
    scanned: int = 0
    indexed: int = 0
    skipped: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def __iter__(self) -> Iterator[ExactVectorIndex | VectorIndexStats]:
        """Поддержать `index, stats = result`."""
        yield self.index
        yield self.stats

    def __getitem__(self, position: int) -> ExactVectorIndex | VectorIndexStats:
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
    reference: ArtifactRef
    derived_by: Derivation | None


def _is_embedding_media_type(media_type: str) -> bool:
    return media_type == EMBEDDING_MEDIA_TYPE or media_type.startswith(_EMBEDDING_MEDIA_PREFIX)


def _is_supported_embedding_media_type(media_type: str) -> bool:
    return media_type == EMBEDDING_MEDIA_TYPE


def _is_embedding_role(role: str) -> bool:
    return role == EMBEDDING_ROLE or role.startswith(f"{EMBEDDING_ROLE}:")


class ArtifactVectorIndexBuilder:
    """Async builder ExactVectorIndex из embedding artifacts storage."""

    def __init__(
        self,
        storage: IStorageEngine,
        *,
        model_key: str | None = None,
        on_error: BuildErrorMode = "raise",
        source_hashes: Mapping[str, str] | None = None,
    ) -> None:
        self._storage = storage
        self._model_key = validate_model_key(model_key) if model_key is not None else None
        self._on_error = _validate_error_mode(on_error)
        self._source_hashes = dict(source_hashes) if source_hashes is not None else {}

    async def build(
        self,
        *,
        model_key: str | None = None,
        on_error: BuildErrorMode | None = None,
    ) -> VectorIndexBuildResult:
        """Просканировать artifacts и вернуть новый ExactVectorIndex + stats."""
        actual_model = validate_model_key(model_key) if model_key is not None else self._model_key
        actual_on_error = _validate_error_mode(on_error) if on_error is not None else self._on_error

        artifacts = await self._storage.list_artifacts()
        entity_refs = await self._collect_entity_refs()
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

            candidates = self._metadata_candidates(artifact_ref, entity_refs)
            if not candidates:
                handle_error(
                    artifact_ref.content_hash,
                    "embedding artifact has no derivation/model_key metadata",
                )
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
                derived_model = model_key_from_derivation(candidate.derived_by)
                if actual_model is not None and derived_model != actual_model:
                    skipped.append(artifact_ref.content_hash)
                    continue
                try:
                    embedding_ref = EmbeddingRef.from_artifact(
                        artifact,
                        candidate.derived_by,
                        source_hash=self._source_hashes.get(artifact_ref.content_hash),
                        dtype=EmbeddingDType.FLOAT32,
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

        index = ExactVectorIndex()
        try:
            index.rebuild(entries)
        except (TypeError, ValueError) as error:
            raise VectorIndexBuildError(f"cannot build vector index: {error}") from error
        stats = index.stats()
        return VectorIndexBuildResult(
            index=index,
            stats=stats,
            scanned=len(artifacts),
            indexed=stats.count,
            skipped=tuple(skipped),
            warnings=tuple(warning_messages),
        )

    async def rebuild(
        self,
        *,
        model_key: str | None = None,
        on_error: BuildErrorMode | None = None,
    ) -> VectorIndexBuildResult:
        """Алиас `build()` для вызывающих, которым важен rebuild."""
        return await self.build(model_key=model_key, on_error=on_error)

    async def _collect_entity_refs(self) -> dict[str, tuple[ArtifactRef, ...]]:
        """Найти embedding ArtifactRef'ы с ролью через entity artifacts."""
        entities = await self._storage.list_entities(archive_id=None)
        by_hash: dict[str, list[ArtifactRef]] = {}
        for entity in entities:
            for role, reference in entity.artifacts.items():
                if not _is_embedding_role(role):
                    continue
                if not _is_embedding_media_type(reference.media_type):
                    continue
                bucket = by_hash.setdefault(reference.content_hash, [])
                if reference not in bucket:
                    bucket.append(reference)
        return {content_hash: tuple(refs) for content_hash, refs in by_hash.items()}

    def _metadata_candidates(
        self,
        artifact_ref: ArtifactRef,
        entity_refs: Mapping[str, tuple[ArtifactRef, ...]],
    ) -> tuple[_ArtifactCandidate, ...]:
        candidates: list[_ArtifactCandidate] = []
        seen: set[tuple[object, ...]] = set()

        def add(reference: ArtifactRef) -> None:
            derivation = reference.derived_by
            key = (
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
            candidates.append(_ArtifactCandidate(reference=reference, derived_by=derivation))

        if artifact_ref.derived_by is not None:
            add(artifact_ref)
        for entity_ref in entity_refs.get(artifact_ref.content_hash, ()):
            add(entity_ref)
        return tuple(candidates)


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
    on_error: BuildErrorMode = "raise",
    source_hashes: Mapping[str, str] | None = None,
) -> VectorIndexBuildResult:
    """Async helper: пересобрать ExactVectorIndex из artifacts storage."""
    return await ArtifactVectorIndexBuilder(
        storage,
        model_key=model_key,
        on_error=on_error,
        source_hashes=source_hashes,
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
