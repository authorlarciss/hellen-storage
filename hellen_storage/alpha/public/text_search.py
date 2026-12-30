"""DTO/порт текстового поиска (ADR-0016 search-plan first slice)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from hellen_axis.psi.contracts.alpha import (
    DEFAULT_ARCHIVE_ID,
    Entity,
    EntityId,
    validate_archive_id,
)


class TextSearchMode(StrEnum):
    """Режим токенизации/матчинга FTS5."""

    UNICODE = "unicode"
    TRIGRAM = "trigram"


@dataclass(frozen=True, slots=True)
class TextSearchQuery:
    """Запрос текстового поиска с archive scope и опциями."""

    query: str
    archive_id: str | None = DEFAULT_ARCHIVE_ID
    limit: int = 50
    axes: tuple[str, ...] | None = None
    mode: TextSearchMode | str = TextSearchMode.UNICODE
    snippet: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.query, str):
            raise TypeError("text search query must be a string")
        if self.archive_id is not None:
            object.__setattr__(self, "archive_id", validate_archive_id(self.archive_id))
        if isinstance(self.limit, bool) or not isinstance(self.limit, int) or self.limit < 1:
            raise ValueError("text search limit must be a positive integer")
        if self.axes is not None:
            if isinstance(self.axes, str):
                raise TypeError("text search axes must be a sequence of axis names, not a string")
            normalized: list[str] = []
            for axis in self.axes:
                if not isinstance(axis, str) or not axis.strip():
                    raise ValueError("text search axes must be non-empty strings")
                if axis not in normalized:
                    normalized.append(axis)
            object.__setattr__(self, "axes", tuple(normalized))
        if not isinstance(self.mode, TextSearchMode):
            if not isinstance(self.mode, str):
                raise TypeError("text search mode must be TextSearchMode or str")
            try:
                object.__setattr__(self, "mode", TextSearchMode(self.mode))
            except ValueError as error:
                raise ValueError(f"unsupported text search mode: {self.mode!r}") from error
        if not isinstance(self.snippet, bool):
            raise ValueError("text search snippet must be bool")


@dataclass(frozen=True, slots=True)
class TextSearchHit:
    """Попадание текстового поиска (строкa entries / scored match)."""

    entity_id: EntityId
    archive_id: str = DEFAULT_ARCHIVE_ID
    axis: str = ""
    text: str = ""
    score: float = 0.0
    snippet: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "entity_id", EntityId(str(self.entity_id)))
        if not str(self.entity_id):
            raise ValueError("text search hit entity_id must be non-empty")
        object.__setattr__(self, "archive_id", validate_archive_id(self.archive_id))
        if not isinstance(self.axis, str):
            raise TypeError("text search hit axis must be a string")
        if not isinstance(self.text, str):
            raise TypeError("text search hit text must be a string")
        if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
            raise TypeError("text search hit score must be a number")
        if not math.isfinite(float(self.score)):
            raise ValueError("text search hit score must be finite")
        object.__setattr__(self, "score", float(self.score))
        if self.snippet is not None and not isinstance(self.snippet, str):
            raise TypeError("text search hit snippet must be a string or None")

    @property
    def id(self) -> EntityId:
        """Алиас `entity_id` для единообразия с SimilarHit."""
        return self.entity_id

    @property
    def entity_key(self) -> tuple[str, EntityId]:
        """Канонический composite key."""
        return (self.archive_id, self.entity_id)


@dataclass(frozen=True, slots=True)
class TextSearchStats:
    """Наблюдаемая статистика текстового индекса."""

    count: int = 0
    entities: int = 0
    archives: tuple[str, ...] = ()
    axes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.count < 0 or self.entities < 0:
            raise ValueError("text search stats counts must be non-negative")
        object.__setattr__(self, "archives", tuple(self.archives))
        object.__setattr__(self, "axes", tuple(self.axes))

    @property
    def entries(self) -> int:
        return self.count

    @property
    def entity_count(self) -> int:
        return self.entities

    @property
    def archive_count(self) -> int:
        return len(self.archives)

    @property
    def axis_count(self) -> int:
        return len(self.axes)

    def __getitem__(self, key: str) -> Any:
        if key in {"count", "entries", "entities", "archives", "axes"}:
            return getattr(self, key)
        raise KeyError(key)


class ITextSearchIndex(ABC):
    """Порт persistent text search index."""

    @abstractmethod
    def upsert(self, entity: Entity, axes: Sequence[str] | None = None) -> None:
        """Заменить все текстовые entries одной entity."""

    @abstractmethod
    def delete(
        self,
        entity: Entity | EntityId | str,
        archive_id: str | None = None,
    ) -> bool:
        """Удалить entries entity; вернуть True, если что-то удалено."""

    @abstractmethod
    def clear(self, archive_id: str | None = DEFAULT_ARCHIVE_ID) -> None:
        """Очистить archive scope (None — все архивы)."""

    @abstractmethod
    def rebuild(
        self,
        entities: Iterable[Entity],
        axes: Sequence[str] | None = None,
    ) -> None:
        """Полностью заменить индекс переданными entity."""

    @abstractmethod
    def search(
        self,
        query: TextSearchQuery | str,
        *,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
        limit: int = 50,
        axes: Sequence[str] | None = None,
        mode: TextSearchMode | str = TextSearchMode.UNICODE,
        snippet: bool = False,
    ) -> tuple[TextSearchHit, ...]:
        """Найти entries по тексту."""

    @abstractmethod
    def list(self, archive_id: str | None = DEFAULT_ARCHIVE_ID) -> tuple[TextSearchHit, ...]:
        """Перечислить indexed entries без scoring."""

    @abstractmethod
    def stats(self, archive_id: str | None = DEFAULT_ARCHIVE_ID) -> TextSearchStats:
        """Статистика индекса в archive scope."""


__all__ = [
    "ITextSearchIndex",
    "TextSearchHit",
    "TextSearchMode",
    "TextSearchQuery",
    "TextSearchStats",
]
