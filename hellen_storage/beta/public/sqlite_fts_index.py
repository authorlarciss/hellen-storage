"""Persistent SQLite FTS5 text search index (ADR-0016 first slice)."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Self

from hellen_axis.psi.contracts.alpha import (
    DEFAULT_ARCHIVE_ID,
    CategoricalValue,
    Entity,
    EntityId,
    TextValue,
    validate_archive_id,
)

from hellen_storage.psi.contracts.alpha import (
    ITextSearchIndex,
    TextSearchHit,
    TextSearchMode,
    TextSearchQuery,
    TextSearchStats,
)

_ENTRY_COLUMNS = ("archive_id", "entity_id", "axis", "text")
_UNICODE_TABLE = "entries"
_TRIGRAM_TABLE = "entries_trigram"
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _validate_axes(axes: Sequence[str] | None) -> tuple[str, ...] | None:
    if axes is None:
        return None
    if isinstance(axes, str):
        raise TypeError("axes must be a sequence of axis names, not a string")
    normalized: list[str] = []
    for axis in axes:
        if not isinstance(axis, str) or not axis.strip():
            raise ValueError("axes must contain non-empty strings")
        if axis not in normalized:
            normalized.append(axis)
    return tuple(normalized)


def _extract_text_rows(
    entity: Entity, axes: Sequence[str] | None = None
) -> tuple[tuple[str, str], ...]:
    selected = _validate_axes(axes)
    rows: set[tuple[str, str]] = set()
    for axis, values in entity.facets.items():
        if selected is not None and axis not in selected:
            continue
        for value in values:
            text: str | None = None
            if (
                isinstance(value, TextValue | CategoricalValue)
                or hasattr(value, "value")
                and isinstance(value.value, str)
            ):
                text = value.value
            if text is None or not text.strip():
                continue
            rows.add((axis, text))
    return tuple(sorted(rows))


class SqliteFtsIndex(ITextSearchIndex):
    """SQLite FTS5 index over `archive_id/entity_id/axis/text` entries."""

    def __init__(self, path: Path | str) -> None:
        self._path = path
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)
            target = str(path)
        else:
            target = path
        self._conn = sqlite3.connect(target)
        self._ensure_tables()

    def _create_table(self, name: str, tokenizer: str) -> None:
        self._conn.execute(
            f"CREATE VIRTUAL TABLE {name} USING fts5("
            "archive_id UNINDEXED, entity_id UNINDEXED, axis UNINDEXED, text, "
            f"tokenize='{tokenizer}')"
        )

    def _ensure_tables(self) -> None:
        try:
            for name, tokenizer in (
                (_UNICODE_TABLE, "unicode61"),
                (_TRIGRAM_TABLE, "trigram"),
            ):
                row = self._conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
                    (name,),
                ).fetchone()
                valid = False
                if row is not None:
                    sql = str(row[0] or "").lower()
                    columns = {
                        str(item[1])
                        for item in self._conn.execute(f"PRAGMA table_info({name})").fetchall()
                    }
                    valid = "fts5" in sql and all(col in columns for col in _ENTRY_COLUMNS)
                if not valid:
                    if row is not None:
                        self._conn.execute(f"DROP TABLE {name}")
                    self._create_table(name, tokenizer)
            self._conn.commit()
        except sqlite3.DatabaseError as error:
            raise ValueError(f"corrupt text search index: {error}") from error

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        del exc_type, exc, tb
        self.close()

    @staticmethod
    def _delete_entity_rows(conn: sqlite3.Connection, archive_id: str, entity_id: EntityId) -> int:
        deleted = 0
        for table in (_UNICODE_TABLE, _TRIGRAM_TABLE):
            cursor = conn.execute(
                f"DELETE FROM {table} WHERE archive_id = ? AND entity_id = ?",
                (archive_id, str(entity_id)),
            )
            deleted += cursor.rowcount if cursor.rowcount > 0 else 0
        return deleted

    @staticmethod
    def _insert_rows(
        conn: sqlite3.Connection,
        rows: Sequence[tuple[str, str, str, str]],
    ) -> None:
        if not rows:
            return
        for table in (_UNICODE_TABLE, _TRIGRAM_TABLE):
            conn.executemany(
                f"INSERT INTO {table} (archive_id, entity_id, axis, text) VALUES (?, ?, ?, ?)",
                rows,
            )

    def upsert(self, entity: Entity, axes: Sequence[str] | None = None) -> None:
        if not isinstance(entity, Entity):
            raise TypeError("entity must be Entity")
        self._ensure_tables()
        rows = tuple(
            (entity.archive_id, str(entity.id), axis, text)
            for axis, text in _extract_text_rows(entity, axes)
        )
        try:
            with self._conn:
                self._delete_entity_rows(self._conn, entity.archive_id, entity.id)
                self._insert_rows(self._conn, rows)
        except sqlite3.DatabaseError as error:
            raise ValueError(f"text search index error: {error}") from error

    def delete(
        self,
        entity: Entity | EntityId | str,
        archive_id: str | None = None,
    ) -> bool:
        self._ensure_tables()
        if isinstance(entity, Entity):
            target_archive = (
                validate_archive_id(archive_id)
                if archive_id is not None
                else validate_archive_id(entity.archive_id)
            )
            entity_id = entity.id
        else:
            entity_id = EntityId(str(entity))
            if not str(entity_id):
                raise ValueError("entity_id must be non-empty")
            target_archive = (
                validate_archive_id(archive_id) if archive_id is not None else DEFAULT_ARCHIVE_ID
            )
        try:
            with self._conn:
                deleted = self._delete_entity_rows(self._conn, target_archive, entity_id)
        except sqlite3.DatabaseError as error:
            raise ValueError(f"text search index error: {error}") from error
        return deleted > 0

    def clear(self, archive_id: str | None = DEFAULT_ARCHIVE_ID) -> None:
        self._ensure_tables()
        scope = validate_archive_id(archive_id) if archive_id is not None else None
        try:
            with self._conn:
                for table in (_UNICODE_TABLE, _TRIGRAM_TABLE):
                    if scope is None:
                        self._conn.execute(f"DELETE FROM {table}")
                    else:
                        self._conn.execute(f"DELETE FROM {table} WHERE archive_id = ?", (scope,))
        except sqlite3.DatabaseError as error:
            raise ValueError(f"text search index error: {error}") from error

    def rebuild(
        self,
        entities: Iterable[Entity],
        axes: Sequence[str] | None = None,
    ) -> None:
        self._ensure_tables()
        pending: dict[tuple[str, str], list[tuple[str, str, str, str]]] = {}
        for entity in entities:
            if not isinstance(entity, Entity):
                raise TypeError("entities must contain Entity items")
            key = (validate_archive_id(entity.archive_id), str(entity.id))
            pending[key] = [
                (key[0], key[1], axis, text) for axis, text in _extract_text_rows(entity, axes)
            ]
        all_rows = [row for rows in pending.values() for row in rows]
        try:
            with self._conn:
                for table in (_UNICODE_TABLE, _TRIGRAM_TABLE):
                    self._conn.execute(f"DELETE FROM {table}")
                self._insert_rows(self._conn, all_rows)
        except sqlite3.DatabaseError as error:
            raise ValueError(f"text search index error: {error}") from error

    @staticmethod
    def _match_query(text: str, mode: TextSearchMode) -> str | None:
        if not text.strip():
            return None
        if mode is TextSearchMode.UNICODE:
            tokens = _TOKEN_RE.findall(text)
            if not tokens:
                return None
            return " AND ".join(f'"{token}"' for token in tokens)
        return '"' + text.strip().replace('"', '""') + '"'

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
        if isinstance(query, TextSearchQuery):
            plan = query
        else:
            actual_mode = mode if isinstance(mode, TextSearchMode) else TextSearchMode(mode)
            plan = TextSearchQuery(
                query=query,
                archive_id=archive_id,
                limit=limit,
                axes=_validate_axes(axes),
                mode=actual_mode,
                snippet=snippet,
            )
        self._ensure_tables()
        match = self._match_query(plan.query, TextSearchMode(plan.mode))
        if match is None:
            return ()
        if plan.axes == ():
            return ()
        table = _UNICODE_TABLE if plan.mode is TextSearchMode.UNICODE else _TRIGRAM_TABLE
        where = [f"{table} MATCH ?"]
        params: list[Any] = [match]
        if plan.archive_id is not None:
            where.append("archive_id = ?")
            params.append(plan.archive_id)
        if plan.axes is not None:
            placeholders = ", ".join("?" for _ in plan.axes)
            where.append(f"axis IN ({placeholders})")
            params.extend(plan.axes)
        snippet_expr = (
            f"snippet({table}, 3, '<mark>', '</mark>', '…', 16)" if plan.snippet else "NULL"
        )
        sql = (
            f"SELECT archive_id, entity_id, axis, text, -bm25({table}) AS score, "
            f"{snippet_expr} FROM {table} WHERE {' AND '.join(where)} "
            f"ORDER BY bm25({table}) ASC, archive_id ASC, entity_id ASC, axis ASC, text ASC "
            "LIMIT ?"
        )
        params.append(plan.limit)
        try:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        except sqlite3.DatabaseError as error:
            raise ValueError(f"corrupt/malformed text search index: {error}") from error
        hits: list[TextSearchHit] = []
        try:
            for row in rows:
                hits.append(
                    TextSearchHit(
                        entity_id=EntityId(str(row[1])),
                        archive_id=str(row[0]),
                        axis=str(row[2]),
                        text=str(row[3]),
                        score=float(row[4]),
                        snippet=None if row[5] is None else str(row[5]),
                    )
                )
        except (TypeError, ValueError) as error:
            raise ValueError(f"corrupt text search row: {error}") from error
        hits.sort(
            key=lambda hit: (
                -hit.score,
                hit.archive_id,
                str(hit.entity_id),
                hit.axis,
                hit.text,
            )
        )
        return tuple(hits[: plan.limit])

    def list(self, archive_id: str | None = DEFAULT_ARCHIVE_ID) -> tuple[TextSearchHit, ...]:
        self._ensure_tables()
        scope = validate_archive_id(archive_id) if archive_id is not None else None
        sql = "SELECT archive_id, entity_id, axis, text FROM entries"
        params: tuple[Any, ...] = ()
        if scope is not None:
            sql += " WHERE archive_id = ?"
            params = (scope,)
        sql += " ORDER BY archive_id, entity_id, axis, text"
        try:
            rows = self._conn.execute(sql, params).fetchall()
        except sqlite3.DatabaseError as error:
            raise ValueError(f"corrupt/malformed text search index: {error}") from error
        try:
            return tuple(
                TextSearchHit(
                    entity_id=EntityId(str(row[1])),
                    archive_id=str(row[0]),
                    axis=str(row[2]),
                    text=str(row[3]),
                    score=0.0,
                    snippet=None,
                )
                for row in rows
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"corrupt text search row: {error}") from error

    def list_entries(
        self, archive_id: str | None = DEFAULT_ARCHIVE_ID
    ) -> tuple[TextSearchHit, ...]:
        return self.list(archive_id=archive_id)

    def stats(self, archive_id: str | None = DEFAULT_ARCHIVE_ID) -> TextSearchStats:
        hits = self.list(archive_id=archive_id)
        archives = tuple(sorted({hit.archive_id for hit in hits}))
        axes = tuple(sorted({hit.axis for hit in hits}))
        entities = len({(hit.archive_id, hit.entity_id) for hit in hits})
        return TextSearchStats(
            count=len(hits),
            entities=entities,
            archives=archives,
            axes=axes,
        )


__all__ = ["SqliteFtsIndex"]
