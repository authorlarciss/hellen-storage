"""Exact in-memory vector index (ADR-0015 Phase G first slice)."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from hellen_storage.psi.contracts.alpha import (
    EmbeddingRef,
    validate_model_key,
    validate_sha256,
)

VectorFilter = Callable[[EmbeddingRef], bool]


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
class VectorHit:
    """Результат exact vector search."""

    ref: EmbeddingRef
    score: float

    def __post_init__(self) -> None:
        if not isinstance(self.ref, EmbeddingRef):
            raise TypeError("vector hit ref must be EmbeddingRef")
        if isinstance(self.score, bool) or not isinstance(self.score, int | float):
            raise TypeError("vector hit score must be a number")
        score = float(self.score)
        if not math.isfinite(score):
            raise ValueError("vector hit score must be finite")
        if not -1.0 <= score <= 1.0:
            raise ValueError("vector hit score must be in [-1, 1]")
        object.__setattr__(self, "score", score)

    @property
    def content_hash(self) -> str:
        return self.ref.content_hash

    @property
    def model_key(self) -> str:
        return self.ref.model_key

    @property
    def source_hash(self) -> str:
        return self.ref.source_hash

    @property
    def dimension(self) -> int:
        return self.ref.dimension

    @property
    def id(self) -> str:
        return self.ref.content_hash

    @property
    def embedding_ref(self) -> EmbeddingRef:
        return self.ref


@dataclass(frozen=True, slots=True)
class _IndexedVector:
    ref: EmbeddingRef
    vector: tuple[float, ...]


class ExactVectorIndex:
    """Brute-force cosine index с партиционированием по model_key.

    Индекс — производная projection: source of truth остаётся
    EmbeddingRef/artifact bytes. `rebuild` полностью заменяет состояние.
    """

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], _IndexedVector] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def list_refs(self) -> tuple[EmbeddingRef, ...]:
        """Все refs в детерминированном порядке."""
        return tuple(
            entry.ref
            for entry in sorted(
                self._entries.values(),
                key=lambda item: (item.ref.model_key, item.ref.content_hash),
            )
        )

    def upsert(self, ref: EmbeddingRef, vector: Sequence[float]) -> None:
        """Добавить/заменить embedding; dimension/model проверяются fail-closed."""
        if not isinstance(ref, EmbeddingRef):
            raise TypeError("ref must be EmbeddingRef")
        if ref.dtype == "sparse":
            raise ValueError("exact index does not support sparse dtype")
        values = _normalize_vector(vector, expected_dimension=ref.dimension)
        key = (ref.model_key, ref.content_hash)
        existing = self._entries.get(key)
        if existing is not None and existing.ref.dimension != ref.dimension:
            raise ValueError(
                f"dimension mismatch for {ref.content_hash}: "
                f"{existing.ref.dimension} != {ref.dimension}"
            )
        other_dimensions = {
            entry.ref.dimension
            for entry_key, entry in self._entries.items()
            if entry_key[0] == ref.model_key and entry_key != key
        }
        if other_dimensions and ref.dimension not in other_dimensions:
            expected = sorted(other_dimensions)
            raise ValueError(
                f"model {ref.model_key!r} uses dimension(s) {expected}, got {ref.dimension}"
            )
        self._entries[key] = _IndexedVector(ref=ref, vector=values)

    def delete(self, key: str | EmbeddingRef, model_key: str | None = None) -> bool:
        """Удалить embedding по content_hash/EmbeddingRef (опционально model_key)."""
        target_model: str | None
        if isinstance(key, EmbeddingRef):
            content_hash = validate_sha256(key.content_hash)
            target_model = validate_model_key(model_key) if model_key is not None else key.model_key
        else:
            content_hash = validate_sha256(key)
            target_model = validate_model_key(model_key) if model_key is not None else None
        removed = [
            entry_key
            for entry_key in self._entries
            if entry_key[1] == content_hash
            and (target_model is None or entry_key[0] == target_model)
        ]
        for entry_key in removed:
            del self._entries[entry_key]
        return bool(removed)

    def clear(self, model_key: str | None = None) -> None:
        """Очистить индекс целиком или только пространство модели."""
        if model_key is None:
            self._entries.clear()
            return
        target_model = validate_model_key(model_key)
        for entry_key in [key for key in self._entries if key[0] == target_model]:
            del self._entries[entry_key]

    def search(
        self,
        vector: Sequence[float],
        model_key: str,
        k: int = 10,
        filters: VectorFilter | None = None,
        min_score: float | None = None,
    ) -> tuple[VectorHit, ...]:
        """Exact cosine search в пространстве одной model_key."""
        target_model = validate_model_key(model_key)
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        if filters is not None and not callable(filters):
            raise TypeError("filters must be callable or None")
        threshold = _validate_min_score(min_score)
        query = _normalize_vector(vector)

        selected = [
            entry for entry in self._entries.values() if entry.ref.model_key == target_model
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

        hits: list[VectorHit] = []
        for entry in selected:
            if filters is not None and not filters(entry.ref):
                continue
            score = _cosine(query, entry.vector)
            if threshold is not None and score < threshold:
                continue
            hits.append(VectorHit(ref=entry.ref, score=score))
        hits.sort(key=lambda hit: (-hit.score, hit.ref.content_hash))
        return tuple(hits[:k])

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
        pending: dict[tuple[str, str], _IndexedVector] = {}

        def add(ref: EmbeddingRef, vector: Sequence[float]) -> None:
            if not isinstance(ref, EmbeddingRef):
                raise TypeError("rebuild entries must contain EmbeddingRef")
            if ref.dtype == "sparse":
                raise ValueError("exact index does not support sparse dtype")
            values = _normalize_vector(vector, expected_dimension=ref.dimension)
            key = (ref.model_key, ref.content_hash)
            if key in pending:
                pending[key] = _IndexedVector(ref=ref, vector=values)
                return
            other_dimensions = {
                entry.ref.dimension
                for entry_key, entry in pending.items()
                if entry_key[0] == ref.model_key
            }
            if other_dimensions and ref.dimension not in other_dimensions:
                raise ValueError(
                    f"model {ref.model_key!r} uses dimension(s) {sorted(other_dimensions)}, "
                    f"got {ref.dimension}"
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
]
