"""Persistent SQLite vector index (ADR-0015 Phase G).

Sync implementation of IVectorIndex: embeddings metadata + float32 vectors
in table `entries`, keyed by `(archive_id, model_key, content_hash)`.
Source of truth remains EmbeddingRef/artifact; index is rebuildable.
"""

from __future__ import annotations

import math
import sqlite3
import struct
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Self, cast

from hellen_storage.beta.public.vector_index import (
    _cosine,
    _normalize_vector,
    _validate_min_score,
)
from hellen_storage.psi.contracts.alpha import (
    DEFAULT_ARCHIVE_ID,
    EmbeddingRef,
    IVectorIndex,
    VectorFilter,
    VectorHit,
    VectorIndexStats,
    validate_archive_id,
    validate_model_key,
    validate_sha256,
)

_TS_FORMAT = "float32"
_ENTRIES_COLUMNS = (
    "archive_id, model_key, content_hash, source_hash, dimension, dtype, "
    "normalized, producer, created_at, vector, object_id, object_kind"
)


class SqliteVectorIndex(IVectorIndex):
    """SQLite-backed exact vector index with transactions and fail-closed reads."""

    def __init__(self, path: Path | str) -> None:
        self._path = path
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)
            target = str(path)
        else:
            target = path
        self._conn = sqlite3.connect(target)
        self._create()

    def _create(self) -> None:
        with self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS entries ("
                "archive_id TEXT NOT NULL, "
                "model_key TEXT NOT NULL, "
                "content_hash TEXT NOT NULL, "
                "source_hash TEXT NOT NULL, "
                "dimension INTEGER NOT NULL, "
                "dtype TEXT NOT NULL, "
                "normalized INTEGER NOT NULL, "
                "producer TEXT NOT NULL, "
                "created_at TEXT NOT NULL, "
                "vector BLOB NOT NULL, "
                "object_id TEXT, "
                "object_kind TEXT, "
                "PRIMARY KEY (archive_id, model_key, content_hash))"
            )
        columns = {
            str(row[1]) for row in self._conn.execute("PRAGMA table_info(entries)").fetchall()
        }
        for missing in ("object_id", "object_kind"):
            if missing not in columns:
                self._conn.execute(f"ALTER TABLE entries ADD COLUMN {missing} TEXT")

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        del exc_type, exc, tb
        self.close()

    def __len__(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM entries").fetchone()
        assert row is not None
        return int(row[0])

    @staticmethod
    def _validate_ref(ref: EmbeddingRef) -> None:
        if not isinstance(ref, EmbeddingRef):
            raise TypeError("ref must be EmbeddingRef")
        if str(ref.dtype) == "sparse":
            raise ValueError("sqlite vector index does not support sparse dtype")

    @staticmethod
    def _pack_vector(ref: EmbeddingRef, vector: Sequence[float]) -> bytes:
        values = _normalize_vector(vector, expected_dimension=ref.dimension)
        try:
            packed = struct.pack(f"<{len(values)}f", *values)
        except (OverflowError, struct.error) as error:
            raise ValueError(f"cannot encode vector as float32: {error}") from error
        SqliteVectorIndex._decode_vector(packed, ref.dimension)
        return packed

    @staticmethod
    def _decode_vector(blob: bytes, dimension: int) -> tuple[float, ...]:
        if not isinstance(blob, bytes | bytearray | memoryview):
            raise ValueError("stored vector must be bytes")
        raw = bytes(blob)
        if dimension < 1:
            raise ValueError("stored vector dimension must be positive")
        if len(raw) != dimension * 4:
            raise ValueError(f"stored vector size {len(raw)} != dimension {dimension} * 4")
        try:
            values = struct.unpack(f"<{dimension}f", raw)
        except struct.error as error:
            raise ValueError(f"cannot decode stored vector: {error}") from error
        if not all(math.isfinite(value) for value in values):
            raise ValueError("stored vector contains non-finite values")
        if all(value == 0.0 for value in values):
            raise ValueError("stored vector is zero vector")
        return values

    @classmethod
    def _row_to_entry(cls, row: tuple[Any, ...]) -> tuple[EmbeddingRef, tuple[float, ...]]:
        archive_id = str(row[0])
        try:
            ref = EmbeddingRef(
                content_hash=str(row[2]),
                model_key=str(row[1]),
                dimension=int(row[4]),
                dtype=str(row[5]),
                normalized=bool(row[6]),
                source_hash=str(row[3]),
                producer=str(row[7]),
                created_at=datetime.fromisoformat(str(row[8])),
                archive_id=archive_id,
                object_id=None if row[10] is None else str(row[10]),
                object_kind=None if row[11] is None else str(row[11]),
            )
            if str(ref.dtype) == "sparse":
                raise ValueError("sparse rows are not supported by sqlite dense index")
            vector = cls._decode_vector(cast(bytes, row[9]), ref.dimension)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"corrupt vector index entry {archive_id}/{row[1]}/{row[2]}: {error}"
            ) from error
        return ref, vector

    def _read_entries(
        self,
        *,
        archive_id: str | None,
        model_key: str | None = None,
    ) -> list[tuple[EmbeddingRef, tuple[float, ...]]]:
        scope = validate_archive_id(archive_id) if archive_id is not None else None
        clauses: list[str] = []
        params: list[object] = []
        if scope is not None:
            clauses.append("archive_id = ?")
            params.append(scope)
        if model_key is not None:
            clauses.append("model_key = ?")
            params.append(validate_model_key(model_key))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT {_ENTRIES_COLUMNS} FROM entries{where} "
            "ORDER BY archive_id, model_key, content_hash",
            tuple(params),
        ).fetchall()
        return [self._row_to_entry(tuple(row)) for row in rows]

    def upsert(self, ref: EmbeddingRef, vector: Sequence[float]) -> None:
        self._validate_ref(ref)
        packed = self._pack_vector(ref, vector)
        archive_id = validate_archive_id(ref.archive_id)
        model_key = validate_model_key(ref.model_key)
        content_hash = validate_sha256(ref.content_hash)
        row = self._conn.execute(
            "SELECT dimension FROM entries "
            "WHERE archive_id = ? AND model_key = ? AND content_hash = ?",
            (archive_id, model_key, content_hash),
        ).fetchone()
        if row is not None and int(row[0]) != ref.dimension:
            raise ValueError(
                f"dimension mismatch for {archive_id}/{content_hash}: "
                f"{int(row[0])} != {ref.dimension}"
            )
        other_dims = [
            int(item[0])
            for item in self._conn.execute(
                "SELECT dimension FROM entries "
                "WHERE archive_id = ? AND model_key = ? AND content_hash <> ?",
                (archive_id, model_key, content_hash),
            ).fetchall()
        ]
        if other_dims and ref.dimension not in other_dims:
            raise ValueError(
                f"model {model_key!r} in archive {archive_id!r} "
                f"uses dimension(s) {sorted(set(other_dims))}, got {ref.dimension}"
            )
        with self._conn:
            self._conn.execute(
                "INSERT INTO entries ("
                "archive_id, model_key, content_hash, source_hash, dimension, dtype, "
                "normalized, producer, created_at, vector, object_id, object_kind"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(archive_id, model_key, content_hash) DO UPDATE SET "
                "source_hash = excluded.source_hash, dimension = excluded.dimension, "
                "dtype = excluded.dtype, normalized = excluded.normalized, "
                "producer = excluded.producer, created_at = excluded.created_at, "
                "vector = excluded.vector, object_id = excluded.object_id, "
                "object_kind = excluded.object_kind",
                (
                    archive_id,
                    model_key,
                    content_hash,
                    ref.source_hash,
                    ref.dimension,
                    str(ref.dtype),
                    int(ref.normalized),
                    ref.producer,
                    ref.created_at.isoformat(),
                    packed,
                    ref.object_id,
                    ref.object_kind,
                ),
            )

    def delete(
        self,
        key: str | EmbeddingRef,
        model_key: str | None = None,
        archive_id: str | None = None,
    ) -> bool:
        target_model: str | None
        if isinstance(key, EmbeddingRef):
            content_hash = validate_sha256(key.content_hash)
            target_model = validate_model_key(model_key) if model_key is not None else key.model_key
            target_archive = (
                validate_archive_id(archive_id) if archive_id is not None else key.archive_id
            )
        else:
            content_hash = validate_sha256(key)
            target_model = validate_model_key(model_key) if model_key is not None else None
            target_archive = (
                validate_archive_id(archive_id) if archive_id is not None else DEFAULT_ARCHIVE_ID
            )
        clauses = ["archive_id = ?", "content_hash = ?"]
        params: list[object] = [target_archive, content_hash]
        if target_model is not None:
            clauses.append("model_key = ?")
            params.append(target_model)
        with self._conn:
            cursor = self._conn.execute(
                f"DELETE FROM entries WHERE {' AND '.join(clauses)}",
                tuple(params),
            )
        return cursor.rowcount > 0

    def clear(
        self,
        model_key: str | None = None,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
    ) -> None:
        scope = validate_archive_id(archive_id) if archive_id is not None else None
        target_model = validate_model_key(model_key) if model_key is not None else None
        clauses: list[str] = []
        params: list[object] = []
        if scope is not None:
            clauses.append("archive_id = ?")
            params.append(scope)
        if target_model is not None:
            clauses.append("model_key = ?")
            params.append(target_model)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._conn:
            self._conn.execute(f"DELETE FROM entries{where}", tuple(params))

    def search(
        self,
        vector: Sequence[float],
        model_key: str,
        k: int = 10,
        filters: VectorFilter | None = None,
        min_score: float | None = None,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
    ) -> tuple[VectorHit[EmbeddingRef], ...]:
        target_model = validate_model_key(model_key)
        scope = validate_archive_id(archive_id) if archive_id is not None else None
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        if filters is not None and not callable(filters):
            raise TypeError("filters must be callable or None")
        threshold = _validate_min_score(min_score)
        query = _normalize_vector(vector)

        entries = self._read_entries(archive_id=scope, model_key=target_model)
        if not entries:
            return ()
        dimensions = {ref.dimension for ref, _ in entries}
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
        for ref, stored_vector in entries:
            if filters is not None and not filters(ref):
                continue
            score = _cosine(query, stored_vector)
            if threshold is not None and score < threshold:
                continue
            hits.append(VectorHit(ref=ref, score=score))
        hits.sort(key=lambda hit: (-hit.score, hit.ref.archive_id, hit.ref.content_hash))
        return tuple(hits[:k])

    def list_refs(self, archive_id: str | None = DEFAULT_ARCHIVE_ID) -> tuple[EmbeddingRef, ...]:
        entries = self._read_entries(archive_id=archive_id)
        return tuple(ref for ref, _ in entries)

    def stats(self, archive_id: str | None = DEFAULT_ARCHIVE_ID) -> VectorIndexStats:
        entries = self._read_entries(archive_id=archive_id)
        archives = tuple(sorted({ref.archive_id for ref, _ in entries}))
        model_keys = tuple(sorted({ref.model_key for ref, _ in entries}))
        dimensions = tuple(sorted({ref.dimension for ref, _ in entries}))
        return VectorIndexStats(
            count=len(entries),
            models=len(model_keys),
            model_keys=model_keys,
            dimensions=dimensions,
            archives=archives,
        )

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
    ) -> None:
        pending: dict[tuple[str, str, str], tuple[EmbeddingRef, bytes]] = {}

        def add(ref: EmbeddingRef, vector: Sequence[float]) -> None:
            self._validate_ref(ref)
            if not isinstance(ref, EmbeddingRef):
                raise TypeError("rebuild entries must contain EmbeddingRef")
            packed = self._pack_vector(ref, vector)
            key = (
                validate_archive_id(ref.archive_id),
                validate_model_key(ref.model_key),
                validate_sha256(ref.content_hash),
            )
            if key in pending:
                pending[key] = (ref, packed)
                return
            other_dims = {
                existing_ref.dimension
                for existing_key, (existing_ref, _) in pending.items()
                if existing_key[0] == key[0] and existing_key[1] == key[1]
            }
            if other_dims and ref.dimension not in other_dims:
                raise ValueError(
                    f"model {ref.model_key!r} in archive {ref.archive_id!r} "
                    f"uses dimension(s) {sorted(other_dims)}, got {ref.dimension}"
                )
            pending[key] = (ref, packed)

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

        with self._conn:
            self._conn.execute("DELETE FROM entries")
            self._conn.executemany(
                "INSERT INTO entries ("
                "archive_id, model_key, content_hash, source_hash, dimension, dtype, "
                "normalized, producer, created_at, vector, object_id, object_kind"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        ref.archive_id,
                        ref.model_key,
                        ref.content_hash,
                        ref.source_hash,
                        ref.dimension,
                        str(ref.dtype),
                        int(ref.normalized),
                        ref.producer,
                        ref.created_at.isoformat(),
                        packed,
                        ref.object_id,
                        ref.object_kind,
                    )
                    for ref, packed in pending.values()
                ],
            )


__all__ = ["SqliteVectorIndex"]
