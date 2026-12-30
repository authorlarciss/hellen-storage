"""Builder SQLite FTS5 text index из storage entities (ADR-0016)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from hellen_storage.beta.public.sqlite_fts_index import SqliteFtsIndex, _validate_axes
from hellen_storage.psi.contracts.alpha import (
    DEFAULT_ARCHIVE_ID,
    IStorageEngine,
    validate_archive_id,
)

_UNSET = object()


class TextSearchIndexBuilder:
    """Async builder SqliteFtsIndex по schema.axes[searchable=True]."""

    def __init__(
        self,
        storage: IStorageEngine,
        path: Path | str | None = None,
        *,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
        axes: Sequence[str] | None = None,
    ) -> None:
        self._storage = storage
        self._path = path
        self._archive_id = validate_archive_id(archive_id) if archive_id is not None else None
        self._axes = _validate_axes(axes)

    async def build(
        self,
        target: SqliteFtsIndex | Path | str | None = None,
        *,
        archive_id: str | None | object = _UNSET,
        axes: Sequence[str] | None | object = _UNSET,
    ) -> SqliteFtsIndex:
        """Собрать индекс из entities storage; target может быть index/путём/None."""
        if archive_id is _UNSET:
            actual_archive = self._archive_id
        elif archive_id is None:
            actual_archive = None
        elif isinstance(archive_id, str):
            actual_archive = validate_archive_id(archive_id)
        else:
            raise TypeError("archive_id must be a string or None")
        actual_axes = self._axes if axes is _UNSET else _validate_axes(axes)  # type: ignore[arg-type]
        schema = await self._storage.get_schema()
        if actual_axes is None:
            search_axes = tuple(axis.name for axis in schema.axes if axis.searchable)
        else:
            search_axes = actual_axes
        if isinstance(target, SqliteFtsIndex):
            index = target
        elif target is not None:
            index = SqliteFtsIndex(target)
        elif self._path is not None:
            index = SqliteFtsIndex(self._path)
        else:
            index = SqliteFtsIndex(":memory:")
        entities = await self._storage.list_entities(
            include_deleted=False, archive_id=actual_archive
        )
        index.rebuild(entities, axes=search_axes)
        return index

    async def build_into(
        self,
        index: SqliteFtsIndex,
        *,
        archive_id: str | None | object = _UNSET,
        axes: Sequence[str] | None | object = _UNSET,
    ) -> SqliteFtsIndex:
        """Заполнить переданный SqliteFtsIndex (alias через build)."""
        if not isinstance(index, SqliteFtsIndex):
            raise TypeError("index must be SqliteFtsIndex")
        return await self.build(index, archive_id=archive_id, axes=axes)


__all__ = ["TextSearchIndexBuilder"]
