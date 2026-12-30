"""Публичный порт векторного индекса (ADR-0015 Phase G).

Контракт v1 зафиксирован как **синхронный**: exact/in-memory и локальные
persistent/ANN адаптеры (SQLite/FAISS-подобные) реализуют его напрямую.
Async I/O адаптер при необходимости оборачивается/выносится в отдельный
runtime-слой, не меняя форму index-контракта.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from hellen_axis.psi.contracts.alpha import DEFAULT_ARCHIVE_ID

from hellen_storage.alpha.public.embedding import EmbeddingRef

VectorFilter = Callable[[EmbeddingRef], bool]


@dataclass(frozen=True, slots=True)
class VectorHit[T]:
    """Общий результат vector-like поиска: ссылка/ключ и cosine score."""

    ref: T
    score: float

    def __post_init__(self) -> None:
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
        """Ключ/хэш записи; для EmbeddingRef — content_hash."""
        value = getattr(self.ref, "content_hash", self.ref)
        return str(value)

    @property
    def archive_id(self) -> str:
        value = getattr(self.ref, "archive_id", "")
        return str(value)

    @property
    def object_id(self) -> str | None:
        value = getattr(self.ref, "object_id", None)
        return None if value is None else str(value)

    @property
    def object_kind(self) -> str | None:
        value = getattr(self.ref, "object_kind", None)
        return None if value is None else str(value)

    @property
    def provider_id(self) -> str | None:
        value = getattr(self.ref, "provider_id", None)
        return None if value is None else str(value)

    @property
    def model_key(self) -> str:
        value = getattr(self.ref, "model_key", "")
        return str(value)

    @property
    def source_hash(self) -> str:
        value = getattr(self.ref, "source_hash", "")
        return str(value)

    @property
    def dimension(self) -> int:
        value = getattr(self.ref, "dimension", 0)
        return value if isinstance(value, int) else 0

    @property
    def id(self) -> str:
        return self.content_hash

    @property
    def embedding_ref(self) -> T:
        return self.ref


@dataclass(frozen=True, slots=True)
class VectorIndexStats:
    """Наблюдаемое состояние индекса для parity/health проверок."""

    count: int
    models: int
    model_keys: tuple[str, ...] = ()
    dimensions: tuple[int, ...] = ()
    archives: tuple[str, ...] = ()
    providers: tuple[str, ...] = ()

    @property
    def entries(self) -> int:
        return self.count

    @property
    def size(self) -> int:
        return self.count

    @property
    def model_count(self) -> int:
        return self.models

    @property
    def archive_count(self) -> int:
        return len(self.archives)

    @property
    def provider_ids(self) -> tuple[str, ...]:
        return self.providers

    @property
    def provider_count(self) -> int:
        return len(self.providers)


class IVectorIndex(ABC):
    """Порт векторного индекса: sync, model-partitioned, top-k."""

    @abstractmethod
    def upsert(self, ref: EmbeddingRef, vector: Sequence[float]) -> None: ...

    @abstractmethod
    def delete(
        self,
        key: str | EmbeddingRef,
        model_key: str | None = None,
        archive_id: str | None = None,
        provider_id: str | None = None,
    ) -> bool: ...

    @abstractmethod
    def clear(
        self,
        model_key: str | None = None,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
        provider_id: str | None = None,
    ) -> None: ...

    @abstractmethod
    def search(
        self,
        vector: Sequence[float],
        model_key: str,
        k: int = 10,
        filters: VectorFilter | None = None,
        min_score: float | None = None,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
        provider_id: str | None = None,
    ) -> tuple[VectorHit[EmbeddingRef], ...]: ...

    @abstractmethod
    def rebuild(
        self,
        refs: (
            Iterable[tuple[EmbeddingRef, Sequence[float]]]
            | Iterable[EmbeddingRef]
            | Mapping[EmbeddingRef, Sequence[float]]
        ) = (),
        vectors: (
            Mapping[str, Sequence[float]] | Mapping[EmbeddingRef, Sequence[float]] | None
        ) = None,
    ) -> None: ...

    @abstractmethod
    def list_refs(
        self,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
        provider_id: str | None = None,
    ) -> tuple[EmbeddingRef, ...]: ...

    @abstractmethod
    def stats(self, archive_id: str | None = DEFAULT_ARCHIVE_ID) -> VectorIndexStats: ...


__all__ = [
    "IVectorIndex",
    "VectorFilter",
    "VectorHit",
    "VectorIndexStats",
]
