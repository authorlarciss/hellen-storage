"""EmbeddingRef metadata и helpers из Artifact/Derivation (ADR-0015).

Вектор — производный immutable artifact, а не ось/объект. EmbeddingRef
хранит метаданные модели и источника; сами числа лежат в artifact bytes.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Self

from hellen_axis.psi.contracts.alpha import (
    DEFAULT_ARCHIVE_ID,
    Artifact,
    ArtifactRef,
    Derivation,
    validate_archive_id,
)

from hellen_storage.alpha.public.blob import validate_sha256

#: Размер одного элемента в байтах для поддерживаемых dtype.
_DTYPE_WIDTH = {
    "float32": 4,
    "float16": 2,
    "int8": 1,
}


class EmbeddingDType(StrEnum):
    """Формат чисел embedding-артефакта."""

    FLOAT32 = "float32"
    FLOAT16 = "float16"
    INT8 = "int8"
    SPARSE = "sparse"


def _coerce_dtype(value: EmbeddingDType | str) -> EmbeddingDType:
    if isinstance(value, EmbeddingDType):
        return value
    if not isinstance(value, str):
        raise ValueError("embedding dtype must be a string or EmbeddingDType")
    try:
        return EmbeddingDType(value)
    except ValueError as error:
        raise ValueError(f"unsupported embedding dtype {value!r}") from error


def _validate_non_empty(value: str, name: str) -> str:
    if not isinstance(value, str) or not value or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be a non-empty trimmed string")
    if any(
        character.isspace() or ord(character) < 32 or ord(character) == 127 for character in value
    ):
        raise ValueError(f"{name} must not contain whitespace or control characters")
    return value


def validate_model_key(value: str) -> str:
    """Проверить ключ модели (`model@version` или иной стабильный ключ)."""
    return _validate_non_empty(value, "model_key")


def validate_source_hash(value: str) -> str:
    """Проверить непустой source hash (алгоритм может быть внешним)."""
    return _validate_non_empty(value, "source_hash")


def validate_producer(value: str) -> str:
    """Проверить производителя embedding."""
    return _validate_non_empty(value, "producer")


def validate_provider_id(value: str) -> str:
    """Проверить id embedding provider (trimmed non-empty, без whitespace/control)."""
    return _validate_non_empty(value, "provider_id")


def validate_object_binding(
    object_id: str | None, object_kind: str | None
) -> tuple[str | None, str | None]:
    """Проверить optional object binding: либо оба None, либо оба non-empty."""
    if (object_id is None) != (object_kind is None):
        raise ValueError("object_id and object_kind must be set together or both None")
    if object_id is None:
        return None, None
    if not isinstance(object_id, str) or not object_id.strip():
        raise ValueError("object_id must be a non-empty string")
    if not isinstance(object_kind, str) or not object_kind.strip():
        raise ValueError("object_kind must be a non-empty string")
    return object_id, object_kind


def model_key_from_derivation(derivation: Derivation | None) -> str | None:
    """`plugin@version` из Derivation или None."""
    if derivation is None:
        return None
    return f"{derivation.plugin}@{derivation.version}"


def created_at_from_derivation(derivation: Derivation | None) -> datetime | None:
    """Время создания производного артефакта из Derivation."""
    if derivation is None:
        return None
    return derivation.at.astimezone(UTC)


def source_hash_of(data: bytes) -> str:
    """sha256 исходных байтов (текста/объекта/chunk)."""
    if not isinstance(data, bytes):
        raise TypeError("source data must be bytes")
    return hashlib.sha256(data).hexdigest()


def source_hash_from_artifact(artifact: Artifact) -> str:
    """Source hash для случая, когда artifact используется как источник."""
    if not isinstance(artifact, Artifact):
        raise TypeError("artifact must be Artifact")
    return artifact.content_hash


def _dimension_from_size(size: int, dtype: EmbeddingDType | str) -> int:
    dtype_enum = _coerce_dtype(dtype)
    if dtype_enum is EmbeddingDType.SPARSE:
        raise ValueError("dimension cannot be derived from sparse embedding bytes")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("embedding artifact must be non-empty")
    width = _DTYPE_WIDTH[dtype_enum.value]
    if size % width:
        raise ValueError(
            f"embedding size {size} is not aligned to {dtype_enum.value} width {width}"
        )
    return size // width


def dimension_from_artifact(
    artifact: Artifact,
    dtype: EmbeddingDType | str = EmbeddingDType.FLOAT32,
) -> int:
    """Вывести dimension из байтов artifact и dtype."""
    if not isinstance(artifact, Artifact):
        raise TypeError("artifact must be Artifact")
    dtype_enum = _coerce_dtype(dtype)
    dimension = _dimension_from_size(len(artifact.data), dtype_enum)
    if dtype_enum is EmbeddingDType.FLOAT32:
        values = struct.unpack(f"<{dimension}f", artifact.data)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("embedding values must be finite")
    elif dtype_enum is EmbeddingDType.FLOAT16:
        values = struct.unpack(f"<{dimension}e", artifact.data)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("embedding values must be finite")
    return dimension


def dimension_from_artifact_ref(
    reference: ArtifactRef,
    dtype: EmbeddingDType | str = EmbeddingDType.FLOAT32,
) -> int:
    """Вывести dimension из ArtifactRef.size и dtype."""
    if not isinstance(reference, ArtifactRef):
        raise TypeError("reference must be ArtifactRef")
    return _dimension_from_size(reference.size, dtype)


#: Явные алиасы для вызывающих, которые говорят "derive_*".
derive_model_key = model_key_from_derivation
derive_dimension = dimension_from_artifact
derive_source_hash = source_hash_from_artifact
derive_created_at = created_at_from_derivation


@dataclass(frozen=True, slots=True)
class EmbeddingRef:
    """Метаданные embedding-артефакта; числа лежат в content-addressed bytes."""

    content_hash: str
    model_key: str
    dimension: int
    dtype: EmbeddingDType | str
    normalized: bool
    source_hash: str
    producer: str
    created_at: datetime
    archive_id: str = DEFAULT_ARCHIVE_ID
    object_id: str | None = None
    object_kind: str | None = None
    provider_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "archive_id", validate_archive_id(self.archive_id))
        if self.provider_id is not None:
            object.__setattr__(self, "provider_id", validate_provider_id(self.provider_id))
        bound_id, bound_kind = validate_object_binding(self.object_id, self.object_kind)
        object.__setattr__(self, "object_id", bound_id)
        object.__setattr__(self, "object_kind", bound_kind)
        validate_sha256(self.content_hash)
        validate_model_key(self.model_key)
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, int):
            raise ValueError("embedding dimension must be an integer")
        if self.dimension < 1:
            raise ValueError("embedding dimension must be positive")
        dtype_enum = _coerce_dtype(self.dtype)
        if not isinstance(self.normalized, bool):
            raise ValueError("embedding normalized must be a boolean")
        validate_source_hash(self.source_hash)
        validate_producer(self.producer)
        if not isinstance(self.created_at, datetime):
            raise ValueError("embedding created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("embedding created_at must be timezone-aware")
        object.__setattr__(self, "dtype", dtype_enum)
        object.__setattr__(self, "created_at", self.created_at.astimezone(UTC))

    @property
    def dtype_value(self) -> str:
        """Строковое значение dtype."""
        return str(self.dtype)

    @classmethod
    def from_artifact(
        cls,
        artifact: Artifact,
        derivation: Derivation | None = None,
        *,
        model_key: str | None = None,
        source_hash: str | None = None,
        producer: str | None = None,
        created_at: datetime | None = None,
        normalized: bool = False,
        dtype: EmbeddingDType | str = EmbeddingDType.FLOAT32,
        source: Artifact | bytes | None = None,
        archive_id: str = DEFAULT_ARCHIVE_ID,
        object_id: str | None = None,
        object_kind: str | None = None,
        provider_id: str | None = None,
    ) -> Self:
        """Собрать EmbeddingRef из embedding Artifact и Derivation.

        `source_hash` можно передать явно, вывести из `source` (Artifact или
        bytes) либо использовать content_hash самого artifact как fallback.
        """
        resolved_model = (
            model_key if model_key is not None else model_key_from_derivation(derivation)
        )
        if resolved_model is None:
            raise ValueError("model_key or derivation is required")
        resolved_created = (
            created_at
            if created_at is not None
            else (derivation.at if derivation is not None else None)
        )
        if resolved_created is None:
            raise ValueError("created_at or derivation is required")
        if source_hash is not None:
            resolved_source = source_hash
        elif isinstance(source, Artifact):
            resolved_source = source_hash_from_artifact(source)
        elif isinstance(source, bytes):
            resolved_source = source_hash_of(source)
        else:
            resolved_source = artifact.content_hash
        resolved_producer = (
            producer
            if producer is not None
            else (derivation.plugin if derivation is not None else resolved_model)
        )
        return cls(
            content_hash=artifact.content_hash,
            model_key=resolved_model,
            dimension=dimension_from_artifact(artifact, dtype),
            dtype=dtype,
            normalized=normalized,
            source_hash=resolved_source,
            producer=resolved_producer,
            created_at=resolved_created,
            archive_id=archive_id,
            object_id=object_id,
            object_kind=object_kind,
            provider_id=provider_id,
        )

    @classmethod
    def from_artifact_ref(
        cls,
        reference: ArtifactRef,
        derivation: Derivation | None = None,
        *,
        model_key: str | None = None,
        source_hash: str | None = None,
        producer: str | None = None,
        created_at: datetime | None = None,
        normalized: bool = False,
        dtype: EmbeddingDType | str = EmbeddingDType.FLOAT32,
        source: Artifact | bytes | None = None,
        archive_id: str = DEFAULT_ARCHIVE_ID,
        object_id: str | None = None,
        object_kind: str | None = None,
        provider_id: str | None = None,
    ) -> Self:
        """Собрать EmbeddingRef из ArtifactRef без чтения bytes."""
        if not isinstance(reference, ArtifactRef):
            raise TypeError("reference must be ArtifactRef")
        resolved_derivation = derivation if derivation is not None else reference.derived_by
        resolved_model = (
            model_key if model_key is not None else model_key_from_derivation(resolved_derivation)
        )
        if resolved_model is None:
            raise ValueError("model_key or derivation is required")
        resolved_created = (
            created_at
            if created_at is not None
            else (resolved_derivation.at if resolved_derivation is not None else None)
        )
        if resolved_created is None:
            raise ValueError("created_at or derivation is required")
        if source_hash is not None:
            resolved_source = source_hash
        elif isinstance(source, Artifact):
            resolved_source = source_hash_from_artifact(source)
        elif isinstance(source, bytes):
            resolved_source = source_hash_of(source)
        else:
            resolved_source = reference.content_hash
        resolved_producer = (
            producer
            if producer is not None
            else (resolved_derivation.plugin if resolved_derivation is not None else resolved_model)
        )
        return cls(
            content_hash=reference.content_hash,
            model_key=resolved_model,
            dimension=dimension_from_artifact_ref(reference, dtype),
            dtype=dtype,
            normalized=normalized,
            source_hash=resolved_source,
            producer=resolved_producer,
            created_at=resolved_created,
            archive_id=archive_id,
            object_id=object_id,
            object_kind=object_kind,
            provider_id=provider_id,
        )


__all__ = [
    "EmbeddingDType",
    "EmbeddingRef",
    "created_at_from_derivation",
    "derive_created_at",
    "derive_dimension",
    "derive_model_key",
    "derive_source_hash",
    "dimension_from_artifact",
    "dimension_from_artifact_ref",
    "model_key_from_derivation",
    "source_hash_from_artifact",
    "source_hash_of",
    "validate_model_key",
    "validate_object_binding",
    "validate_producer",
    "validate_provider_id",
    "validate_source_hash",
]
