"""Exact in-memory vector index (ADR-0015 Phase G first slice)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from hellen_storage.psi.contracts.alpha import (
    DEFAULT_ARCHIVE_ID,
    EmbeddingRef,
    IVectorIndex,
    VectorFilter,
    VectorHit,
    VectorIndexStats,
    validate_archive_id,
    validate_model_key,
    validate_provider_id,
    validate_sha256,
)


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    score = dot / (left_norm * right_norm)
    return max(-1.0, min(1.0, score))


def _normalize_vector(
    vector: Sequence[float],
    *,
    expected_dimension: int | None = None,
    label: str = "vector",
) -> tuple[float, ...]:
    if isinstance(vector, (str, bytes, bytearray)):
        raise TypeError(f"{label} must be a sequence of numbers")
    try:
        raw_values = tuple(vector)
    except TypeError as error:
        raise TypeError(f"{label} must be a sequence of numbers") from error
    if not raw_values:
        raise ValueError(f"{label} must be non-empty")
    values: list[float] = []
    for value in raw_values:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{label} elements must be numbers")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{label} elements must be finite")
        values.append(number)
    if expected_dimension is not None and len(values) != expected_dimension:
        raise ValueError(
            f"{label} dimension mismatch: expected {expected_dimension}, got {len(values)}"
        )
    if all(value == 0.0 for value in values):
        raise ValueError(f"{label} must not be zero vector")
    return tuple(values)


def _validate_min_score(min_score: float | None) -> float | None:
    if min_score is None:
        return None
    if isinstance(min_score, bool) or not isinstance(min_score, int | float):
        raise TypeError("min_score must be a number or None")
    value = float(min_score)
    if not math.isfinite(value):
        raise ValueError("min_score must be finite")
    return value


@dataclass(frozen=True, slots=True)
class _IndexedVector:
    ref: EmbeddingRef
    vector: tuple[float, ...]


class ExactVectorIndex(IVectorIndex):
    """Brute-force cosine index с партиционированием по archive/provider/model.

    Ключ: `(archive_id, provider_id or '', model_key, content_hash)`.
    Default scope — `legacy`; явный `archive_id=None` означает все архивы.
    """

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str, str, str], _IndexedVector] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def list_refs(
        self,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
        provider_id: str | None = None,
    ) -> tuple[EmbeddingRef, ...]:
        """Refs в детерминированном порядке; default scope — legacy."""
        scope = validate_archive_id(archive_id) if archive_id is not None else None
        provider = validate_provider_id(provider_id) if provider_id is not None else None
        return tuple(
            sorted(
                (
                    entry.ref
                    for key, entry in self._entries.items()
                    if (scope is None or key[0] == scope)
                    and (provider is None or (entry.ref.provider_id or "") == provider)
                ),
                key=lambda ref: (
                    ref.archive_id,
                    ref.provider_id or "",
                    ref.model_key,
                    ref.content_hash,
                ),
            )
        )

    def upsert(self, ref: EmbeddingRef, vector: Sequence[float]) -> None:
        """Добавить/заменить embedding; dimension/model проверяются fail-closed."""
        if not isinstance(ref, EmbeddingRef):
            raise TypeError("ref must be EmbeddingRef")
        if ref.dtype == "sparse":
            raise ValueError("exact index does not support sparse dtype")
        values = _normalize_vector(vector, expected_dimension=ref.dimension)
        provider = ref.provider_id or ""
        key = (ref.archive_id, provider, ref.model_key, ref.content_hash)
        existing = self._entries.get(key)
        if existing is not None and existing.ref.dimension != ref.dimension:
            raise ValueError(
                f"dimension mismatch for {ref.archive_id}/{ref.content_hash}: "
                f"{existing.ref.dimension} != {ref.dimension}"
            )
        other_dimensions = {
            entry.ref.dimension
            for entry_key, entry in self._entries.items()
            if entry_key[0] == ref.archive_id
            and entry_key[1] == provider
            and entry_key[2] == ref.model_key
            and entry_key != key
        }
        if other_dimensions and ref.dimension not in other_dimensions:
            expected = sorted(other_dimensions)
            raise ValueError(
                f"model {ref.model_key!r} in archive {ref.archive_id!r} "
                f"uses dimension(s) {expected}, got {ref.dimension}"
            )
        self._entries[key] = _IndexedVector(ref=ref, vector=values)

    def delete(
        self,
        key: str | EmbeddingRef,
        model_key: str | None = None,
        archive_id: str | None = None,
        provider_id: str | None = None,
    ) -> bool:
        """Удалить embedding archive/provider-aware.

        EmbeddingRef использует свой archive/provider, если явные не заданы;
        строка по умолчанию ищет в legacy среди всех провайдеров.
        """
        target_model: str | None
        target_archive: str
        target_provider: str | None
        if isinstance(key, EmbeddingRef):
            content_hash = validate_sha256(key.content_hash)
            target_model = validate_model_key(model_key) if model_key is not None else key.model_key
            target_archive = (
                validate_archive_id(archive_id) if archive_id is not None else key.archive_id
            )
            target_provider = (
                validate_provider_id(provider_id)
                if provider_id is not None
                else (key.provider_id or "")
            )
        else:
            content_hash = validate_sha256(key)
            target_model = validate_model_key(model_key) if model_key is not None else None
            target_archive = (
                validate_archive_id(archive_id) if archive_id is not None else DEFAULT_ARCHIVE_ID
            )
            target_provider = validate_provider_id(provider_id) if provider_id is not None else None
        removed = [
            entry_key
            for entry_key in self._entries
            if entry_key[0] == target_archive
            and entry_key[3] == content_hash
            and (target_model is None or entry_key[2] == target_model)
            and (target_provider is None or entry_key[1] == target_provider)
        ]
        for entry_key in removed:
            del self._entries[entry_key]
        return bool(removed)

    def clear(
        self,
        model_key: str | None = None,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
        provider_id: str | None = None,
    ) -> None:
        """Очистить индекс archive/model/provider-aware; None archive — все архивы."""
        scope = validate_archive_id(archive_id) if archive_id is not None else None
        target_model = validate_model_key(model_key) if model_key is not None else None
        target_provider = validate_provider_id(provider_id) if provider_id is not None else None
        to_remove = [
            key
            for key in self._entries
            if (scope is None or key[0] == scope)
            and (target_model is None or key[2] == target_model)
            and (target_provider is None or key[1] == target_provider)
        ]
        for key in to_remove:
            del self._entries[key]

    def search(
        self,
        vector: Sequence[float],
        model_key: str,
        k: int = 10,
        filters: VectorFilter | None = None,
        min_score: float | None = None,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
        provider_id: str | None = None,
    ) -> tuple[VectorHit[EmbeddingRef], ...]:
        """Exact cosine search в archive/provider scope и model_key."""
        target_model = validate_model_key(model_key)
        scope = validate_archive_id(archive_id) if archive_id is not None else None
        target_provider = validate_provider_id(provider_id) if provider_id is not None else None
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        if filters is not None and not callable(filters):
            raise TypeError("filters must be callable or None")
        threshold = _validate_min_score(min_score)
        query = _normalize_vector(vector)

        selected = [
            entry
            for key, entry in self._entries.items()
            if entry.ref.model_key == target_model
            and (scope is None or key[0] == scope)
            and (target_provider is None or key[1] == target_provider)
        ]
        if not selected:
            return ()
        dimensions = {entry.ref.dimension for entry in selected}
        if len(dimensions) > 1:
            raise ValueError(
                f"model {target_model!r} has inconsistent dimensions: {sorted(dimensions)}"
            )
        expected_dimension = next(iter(dimensions))
        if len(query) != expected_dimension:
            raise ValueError(
                f"query dimension mismatch for model {target_model!r}: "
                f"expected {expected_dimension}, got {len(query)}"
            )

        hits: list[VectorHit[EmbeddingRef]] = []
        for entry in selected:
            if filters is not None and not filters(entry.ref):
                continue
            score = _cosine(query, entry.vector)
            if threshold is not None and score < threshold:
                continue
            hits.append(VectorHit(ref=entry.ref, score=score))
        hits.sort(
            key=lambda hit: (
                -hit.score,
                hit.ref.archive_id,
                hit.ref.provider_id or "",
                hit.ref.content_hash,
            )
        )
        return tuple(hits[:k])

    def stats(self, archive_id: str | None = DEFAULT_ARCHIVE_ID) -> VectorIndexStats:
        scope = validate_archive_id(archive_id) if archive_id is not None else None
        entries = [
            entry for key, entry in self._entries.items() if scope is None or key[0] == scope
        ]
        archives = tuple(sorted({entry.ref.archive_id for entry in entries}))
        model_keys = tuple(sorted({entry.ref.model_key for entry in entries}))
        dimensions = tuple(sorted({entry.ref.dimension for entry in entries}))
        providers = tuple(
            sorted(
                {entry.ref.provider_id for entry in entries if entry.ref.provider_id is not None}
            )
        )
        return VectorIndexStats(
            count=len(entries),
            models=len(model_keys),
            model_keys=model_keys,
            dimensions=dimensions,
            archives=archives,
            providers=providers,
        )

    def rebuild(
        self,
        refs: (
            Iterable[tuple[EmbeddingRef, Sequence[float]]]
            | Iterable[EmbeddingRef]
            | Mapping[EmbeddingRef, Sequence[float]]
        ) = (),
        vectors: Mapping[str, Sequence[float]]
        | Mapping[EmbeddingRef, Sequence[float]]
        | None = None,
    ) -> None:
        """Полностью пересобрать индекс из `(ref, vector)` или refs+vectors."""
        pending: dict[tuple[str, str, str, str], _IndexedVector] = {}

        def add(ref: EmbeddingRef, vector: Sequence[float]) -> None:
            if not isinstance(ref, EmbeddingRef):
                raise TypeError("rebuild entries must contain EmbeddingRef")
            if ref.dtype == "sparse":
                raise ValueError("exact index does not support sparse dtype")
            values = _normalize_vector(vector, expected_dimension=ref.dimension)
            provider = ref.provider_id or ""
            key = (ref.archive_id, provider, ref.model_key, ref.content_hash)
            if key in pending:
                pending[key] = _IndexedVector(ref=ref, vector=values)
                return
            other_dimensions = {
                entry.ref.dimension
                for entry_key, entry in pending.items()
                if entry_key[0] == ref.archive_id
                and entry_key[1] == provider
                and entry_key[2] == ref.model_key
            }
            if other_dimensions and ref.dimension not in other_dimensions:
                raise ValueError(
                    f"model {ref.model_key!r} in archive {ref.archive_id!r} "
                    f"uses dimension(s) {sorted(other_dimensions)}, got {ref.dimension}"
                )
            pending[key] = _IndexedVector(ref=ref, vector=values)

        if isinstance(refs, Mapping) and vectors is None:
            for item_ref, item_vector in refs.items():
                add(item_ref, item_vector)
        else:
            for item in refs:
                if isinstance(item, EmbeddingRef):
                    if vectors is None:
                        raise ValueError(
                            "rebuild requires vectors mapping when given bare EmbeddingRef items"
                        )
                    lookup = cast(Mapping[object, Sequence[float]], vectors)
                    vector = lookup.get(item.content_hash)
                    if vector is None:
                        vector = lookup.get(item)
                    if vector is None:
                        raise ValueError(f"missing vector for embedding {item.content_hash}")
                    add(item, vector)
                    continue
                if not isinstance(item, tuple | list) or len(item) != 2:
                    raise ValueError("rebuild entries must be (EmbeddingRef, vector) pairs")
                item_ref, item_vector = item
                if not isinstance(item_ref, EmbeddingRef):
                    raise TypeError("rebuild entry must start with EmbeddingRef")
                add(item_ref, item_vector)
        self._entries = pending


__all__ = [
    "ExactVectorIndex",
    "VectorFilter",
    "VectorHit",
    "VectorIndexStats",
]
