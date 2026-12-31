"""Optional HNSW vector index adapter (ADR-0016 Phase G).

`hnswlib` is an optional dependency and is imported lazily only when the
adapter is explicitly instantiated. Missing dependency fails closed with
`HnswUnavailableError` (ImportError); the default resolvers continue to use
Exact/SQLite indexes. Tests may inject a fake `hnswlib` module via
`hnswlib_module=` (or `sys.modules["hnswlib"]`).

Persistence layout (directory path):
  metadata.sqlite  — canonical refs + float32 vectors + labels
  hnsw/<hash>.bin  — hnswlib partition save/load files

Each partition is keyed by `(archive_id, provider_id or '', model_key, dimension)`.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import math
import sqlite3
import struct
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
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
    validate_provider_id,
    validate_sha256,
)

EntryKey = tuple[str, str, str, int, str]
PartitionKey = tuple[str, str, str, int]


class HnswUnavailableError(ImportError):
    """Optional hnswlib dependency is unavailable."""


@dataclass(slots=True)
class _Partition:
    key: PartitionKey
    index: Any
    max_elements: int
    label_to_key: dict[int, EntryKey]
    entry_keys: set[EntryKey]
    next_label: int
    file_path: Path


@dataclass(frozen=True, slots=True)
class _Entry:
    ref: EmbeddingRef
    vector: tuple[float, ...]
    label: int


_META_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS entries ("
    "archive_id TEXT NOT NULL, "
    "provider_id TEXT NOT NULL DEFAULT '', "
    "model_key TEXT NOT NULL, "
    "dimension INTEGER NOT NULL, "
    "content_hash TEXT NOT NULL, "
    "source_hash TEXT NOT NULL, "
    "dtype TEXT NOT NULL, "
    "normalized INTEGER NOT NULL, "
    "producer TEXT NOT NULL, "
    "created_at TEXT NOT NULL, "
    "vector BLOB NOT NULL, "
    "object_id TEXT, "
    "object_kind TEXT, "
    "label INTEGER NOT NULL, "
    "PRIMARY KEY (archive_id, provider_id, model_key, dimension, content_hash))"
)
_META_COLUMNS = (
    "archive_id, provider_id, model_key, dimension, content_hash, source_hash, dtype, "
    "normalized, producer, created_at, vector, object_id, object_kind, label"
)


class HnswVectorIndex(IVectorIndex):
    """Approximate HNSW adapter with exact small-partition reranking/fallback."""

    def __init__(
        self,
        path: Path | str,
        *,
        hnswlib_module: Any | None = None,
        M: int = 16,  # noqa: N803 - hnswlib public parameter name
        ef_construction: int = 200,
        ef_search: int = 50,
        random_seed: int = 100,
        exact_scan_threshold: int = 256,
    ) -> None:
        self._path = Path(path)
        self._hnsw = hnswlib_module if hnswlib_module is not None else self._import_hnswlib()
        if not callable(getattr(self._hnsw, "Index", None)):
            raise TypeError("hnswlib_module must expose Index")
        if isinstance(M, bool) or not isinstance(M, int) or M < 2:
            raise ValueError("M must be an integer >= 2")
        if (
            isinstance(ef_construction, bool)
            or not isinstance(ef_construction, int)
            or ef_construction < 1
        ):
            raise ValueError("ef_construction must be a positive integer")
        if isinstance(ef_search, bool) or not isinstance(ef_search, int) or ef_search < 1:
            raise ValueError("ef_search must be a positive integer")
        if isinstance(random_seed, bool) or not isinstance(random_seed, int):
            raise ValueError("random_seed must be an integer")
        if (
            isinstance(exact_scan_threshold, bool)
            or not isinstance(exact_scan_threshold, int)
            or exact_scan_threshold < 0
        ):
            raise ValueError("exact_scan_threshold must be a non-negative integer")
        self._M = M
        self._ef_construction = ef_construction
        self._ef_search = ef_search
        self._random_seed = random_seed
        self._exact_scan_threshold = exact_scan_threshold

        self._path.mkdir(parents=True, exist_ok=True)
        self._hnsw_dir = self._path / "hnsw"
        self._hnsw_dir.mkdir(parents=True, exist_ok=True)
        self._meta_path = self._path / "metadata.sqlite"
        self._conn = sqlite3.connect(str(self._meta_path))
        self._conn.execute(_META_SCHEMA)
        self._conn.commit()

        self._entries: dict[EntryKey, _Entry] = {}
        self._partitions: dict[PartitionKey, _Partition] = {}
        self._load_state()

    @staticmethod
    def _import_hnswlib() -> Any:
        try:
            return importlib.import_module("hnswlib")
        except ImportError as error:
            raise HnswUnavailableError(
                "optional dependency hnswlib is not installed; "
                "install hnswlib or use ExactVectorIndex/SqliteVectorIndex"
            ) from error

    @staticmethod
    def is_available() -> bool:
        try:
            importlib.import_module("hnswlib")
            return True
        except ImportError:
            return False

    def close(self) -> None:
        with contextlib.suppress(sqlite3.Error):
            self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        del exc_type, exc, tb
        self.close()

    def __len__(self) -> int:
        return len(self._entries)

    @staticmethod
    def _entry_key(ref: EmbeddingRef) -> EntryKey:
        archive = validate_archive_id(ref.archive_id)
        provider = ref.provider_id or ""
        model = validate_model_key(ref.model_key)
        content_hash = validate_sha256(ref.content_hash)
        return (archive, provider, model, ref.dimension, content_hash)

    @staticmethod
    def _partition_key(key: EntryKey) -> PartitionKey:
        return (key[0], key[1], key[2], key[3])

    def _partition_path(self, key: PartitionKey) -> Path:
        digest = hashlib.sha256(repr(key).encode("utf-8")).hexdigest()
        return self._hnsw_dir / f"{digest}.bin"

    @staticmethod
    def _validate_ref(ref: EmbeddingRef) -> None:
        if not isinstance(ref, EmbeddingRef):
            raise TypeError("ref must be EmbeddingRef")
        if str(ref.dtype) == "sparse":
            raise ValueError("hnsw vector index does not support sparse dtype")

    @staticmethod
    def _pack_vector(ref: EmbeddingRef, vector: Sequence[float]) -> tuple[tuple[float, ...], bytes]:
        values = _normalize_vector(vector, expected_dimension=ref.dimension)
        try:
            packed = struct.pack(f"<{len(values)}f", *values)
        except (OverflowError, struct.error) as error:
            raise ValueError(f"cannot encode vector as float32: {error}") from error
        HnswVectorIndex._decode_vector(packed, ref.dimension)
        return values, packed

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

    def _new_index(self, dimension: int, max_elements: int) -> Any:
        index = self._hnsw.Index(space="cosine", dim=dimension)
        index.init_index(
            max_elements=max(max_elements, 1),
            ef_construction=self._ef_construction,
            M=self._M,
            random_seed=self._random_seed,
        )
        return index

    def _load_index(self, dimension: int, max_elements: int, file_path: Path) -> Any:
        index = self._hnsw.Index(space="cosine", dim=dimension)
        try:
            index.load_index(str(file_path), max_elements=max(max_elements, 1))
        except TypeError:
            index.load_index(str(file_path))
        return index

    def _add_label(self, index: Any, vector: Sequence[float], label: int) -> None:
        vector_list = [float(value) for value in vector]
        if hasattr(index, "add_items"):
            index.add_items([vector_list], [label])
        elif hasattr(index, "add_item"):
            index.add_item(vector_list, label)
        else:
            raise ValueError("hnswlib Index has no add_items/add_item")

    def _delete_label(self, index: Any, label: int) -> None:
        if hasattr(index, "mark_deleted"):
            index.mark_deleted(label)
            return
        if hasattr(index, "delete_items"):
            index.delete_items([label])
            return
        raise AttributeError("hnswlib Index has no mark_deleted/delete_items")

    def _resize_if_needed(self, part: _Partition) -> None:
        if part.next_label < part.max_elements:
            return
        new_max = max(part.max_elements * 2, part.next_label + 1, 1)
        if hasattr(part.index, "resize_index"):
            part.index.resize_index(new_max)
            part.max_elements = new_max
            return
        # Fallback: rebuild partition index with a larger capacity.
        self._rebuild_partition(part, new_max)
        part.max_elements = new_max

    def _rebuild_partition(self, part: _Partition, max_elements: int) -> None:
        index = self._new_index(part.key[3], max_elements)
        for key in sorted(part.entry_keys):
            entry = self._entries[key]
            self._add_label(index, entry.vector, entry.label)
        part.index = index

    def _ensure_partition(self, part_key: PartitionKey) -> _Partition:
        existing = self._partitions.get(part_key)
        if existing is not None:
            return existing
        dimension = part_key[3]
        max_elements = max(64, 1)
        file_path = self._partition_path(part_key)
        index = self._new_index(dimension, max_elements)
        part = _Partition(
            key=part_key,
            index=index,
            max_elements=max_elements,
            label_to_key={},
            entry_keys=set(),
            next_label=0,
            file_path=file_path,
        )
        self._partitions[part_key] = part
        return part

    def _save_partition(self, part: _Partition) -> None:
        try:
            part.index.save_index(str(part.file_path))
        except Exception as error:  # optional backend errors fail closed
            raise ValueError(f"cannot persist hnsw partition {part.key}: {error}") from error

    @staticmethod
    def _normalize_labels(raw: Any) -> list[int]:
        """Привести labels из hnswlib/fake к list[int] без bool-проверок ndarray."""
        if raw is None:
            return []
        if hasattr(raw, "tolist"):
            raw = raw.tolist()
        elif not isinstance(raw, (list, tuple)):
            try:
                raw = list(raw)
            except TypeError as error:
                raise ValueError(f"corrupt hnsw query labels: {error}") from error
        if not isinstance(raw, (list, tuple)):
            raise ValueError("corrupt hnsw query labels: expected sequence")
        if len(raw) == 0:
            return []
        first = raw[0]
        row = first if isinstance(first, (list, tuple)) else raw
        try:
            return [int(label) for label in row]
        except (TypeError, ValueError) as error:
            raise ValueError(f"corrupt hnsw query labels: {error}") from error

    def _query_labels(self, part: _Partition, query: Sequence[float], k: int) -> list[int]:
        if not part.entry_keys:
            return []
        if not hasattr(part.index, "knn_query"):
            raise ValueError("hnswlib Index has no knn_query")
        if hasattr(part.index, "set_ef"):
            with contextlib.suppress(Exception):
                part.index.set_ef(max(self._ef_search, k))
        request_k = min(max(k, 1), len(part.entry_keys))
        try:
            labels, _distances = part.index.knn_query([list(query)], request_k)
        except Exception as error:
            raise ValueError(f"hnsw search failed for partition {part.key}: {error}") from error
        return self._normalize_labels(labels)

    def _search_partition(
        self,
        part: _Partition,
        query: Sequence[float],
        k: int,
        filters: VectorFilter | None,
        threshold: float | None,
    ) -> list[VectorHit[EmbeddingRef]]:
        if not part.entry_keys:
            return []
        labels = self._query_labels(part, query, k)
        candidate_keys: list[EntryKey]
        if (
            len(part.entry_keys) <= self._exact_scan_threshold
            or filters is not None
            or threshold is not None
            or len(labels) >= len(part.entry_keys)
            or not labels
        ):
            candidate_keys = sorted(part.entry_keys)
        else:
            candidate_keys = [
                part.label_to_key[label] for label in labels if label in part.label_to_key
            ]
            if len(candidate_keys) < k:
                candidate_keys = sorted(part.entry_keys)
        hits: list[VectorHit[EmbeddingRef]] = []
        seen: set[EntryKey] = set()
        for key in candidate_keys:
            if key in seen or key not in self._entries:
                continue
            seen.add(key)
            entry = self._entries[key]
            if filters is not None and not filters(entry.ref):
                continue
            score = _cosine(query, entry.vector)
            if threshold is not None and score < threshold:
                continue
            hits.append(VectorHit(ref=entry.ref, score=score))
        return hits

    def _load_state(self) -> None:
        try:
            rows = self._conn.execute(
                f"SELECT {_META_COLUMNS} FROM entries "
                "ORDER BY archive_id, provider_id, model_key, dimension, content_hash"
            ).fetchall()
        except sqlite3.DatabaseError as error:
            raise ValueError(f"corrupt hnsw metadata: {error}") from error
        try:
            for row in rows:
                archive = str(row[0])
                provider_raw = str(row[1] or "")
                ref = EmbeddingRef(
                    content_hash=str(row[4]),
                    model_key=str(row[2]),
                    dimension=int(row[3]),
                    dtype=str(row[6]),
                    normalized=bool(row[7]),
                    source_hash=str(row[5]),
                    producer=str(row[8]),
                    created_at=datetime.fromisoformat(str(row[9])),
                    archive_id=archive,
                    object_id=None if row[11] is None else str(row[11]),
                    object_kind=None if row[12] is None else str(row[12]),
                    provider_id=provider_raw or None,
                )
                if str(ref.dtype) == "sparse":
                    raise ValueError("sparse rows are not supported by hnsw dense index")
                vector = self._decode_vector(cast(bytes, row[10]), ref.dimension)
                label = int(row[13])
                key = self._entry_key(ref)
                if key in self._entries:
                    raise ValueError(f"duplicate metadata key {key}")
                self._entries[key] = _Entry(ref=ref, vector=vector, label=label)
        except (TypeError, ValueError) as error:
            raise ValueError(f"corrupt hnsw metadata row: {error}") from error

        by_partition: dict[PartitionKey, list[EntryKey]] = {}
        for key in self._entries:
            by_partition.setdefault(self._partition_key(key), []).append(key)
        for part_key, keys in by_partition.items():
            dimension = part_key[3]
            max_label = max(self._entries[key].label for key in keys)
            max_elements = max(64, max_label + 1)
            file_path = self._partition_path(part_key)
            part = _Partition(
                key=part_key,
                index=self._new_index(dimension, max_elements),
                max_elements=max_elements,
                label_to_key={},
                entry_keys=set(keys),
                next_label=max_label + 1,
                file_path=file_path,
            )
            loaded = False
            if file_path.exists():
                try:
                    part.index = self._load_index(dimension, max_elements, file_path)
                    loaded = True
                    for key in keys:
                        entry = self._entries[key]
                        part.label_to_key[entry.label] = key
                except Exception:
                    loaded = False
            if not loaded:
                part.label_to_key = {}
                part.index = self._new_index(dimension, max_elements)
                try:
                    for key in sorted(keys):
                        entry = self._entries[key]
                        self._add_label(part.index, entry.vector, entry.label)
                        part.label_to_key[entry.label] = key
                    self._save_partition(part)
                except Exception as error:
                    raise ValueError(
                        f"cannot rebuild hnsw partition {part_key}: {error}"
                    ) from error
            self._partitions[part_key] = part

    def upsert(self, ref: EmbeddingRef, vector: Sequence[float]) -> None:
        self._validate_ref(ref)
        values, packed = self._pack_vector(ref, vector)
        key = self._entry_key(ref)
        existing = self._entries.get(key)
        if existing is not None:
            self._remove_entry(existing, key, persist=True)
        part_key = self._partition_key(key)
        part = self._ensure_partition(part_key)
        self._resize_if_needed(part)
        label = part.next_label
        if existing is not None:
            label = max(label, existing.label + 1)
        # next_label always exceeds any previously used label after remove/upsert
        if label < part.next_label:
            label = part.next_label
        part.next_label = max(part.next_label, label + 1)
        try:
            self._add_label(part.index, values, label)
        except Exception as error:
            raise ValueError(f"cannot add vector to hnsw partition: {error}") from error
        entry = _Entry(ref=ref, vector=values, label=label)
        self._entries[key] = entry
        part.label_to_key[label] = key
        part.entry_keys.add(key)
        try:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO entries ("
                    "archive_id, provider_id, model_key, dimension, content_hash, source_hash, "
                    "dtype, normalized, producer, created_at, vector, object_id, object_kind, label"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(archive_id, provider_id, model_key, dimension, content_hash) "
                    "DO UPDATE SET source_hash = excluded.source_hash, dtype = excluded.dtype, "
                    "normalized = excluded.normalized, producer = excluded.producer, "
                    "created_at = excluded.created_at, vector = excluded.vector, "
                    "object_id = excluded.object_id, object_kind = excluded.object_kind, "
                    "label = excluded.label",
                    (
                        key[0],
                        key[1],
                        key[2],
                        key[3],
                        key[4],
                        ref.source_hash,
                        str(ref.dtype),
                        int(ref.normalized),
                        ref.producer,
                        ref.created_at.isoformat(),
                        packed,
                        ref.object_id,
                        ref.object_kind,
                        label,
                    ),
                )
        except sqlite3.DatabaseError as error:
            raise ValueError(f"cannot persist hnsw metadata: {error}") from error
        self._save_partition(part)

    def _remove_entry(self, entry: _Entry, key: EntryKey, *, persist: bool) -> None:
        part_key = self._partition_key(key)
        part = self._partitions.get(part_key)
        if part is not None:
            try:
                self._delete_label(part.index, entry.label)
            except AttributeError:
                part.entry_keys.discard(key)
                part.label_to_key.pop(entry.label, None)
                self._entries.pop(key, None)
                self._rebuild_partition(part, part.max_elements)
                if persist:
                    self._save_partition(part)
                return
            except Exception as error:
                raise ValueError(f"cannot delete vector from hnsw partition: {error}") from error
            part.label_to_key.pop(entry.label, None)
            part.entry_keys.discard(key)
        self._entries.pop(key, None)
        if persist:
            try:
                with self._conn:
                    self._conn.execute(
                        "DELETE FROM entries WHERE archive_id = ? AND provider_id = ? "
                        "AND model_key = ? AND dimension = ? AND content_hash = ?",
                        key,
                    )
            except sqlite3.DatabaseError as error:
                raise ValueError(f"cannot persist hnsw metadata delete: {error}") from error
            if part is not None:
                if not part.entry_keys:
                    self._partitions.pop(part_key, None)
                    try:
                        part.file_path.unlink(missing_ok=True)
                    except OSError as error:
                        raise ValueError(f"cannot remove hnsw partition file: {error}") from error
                else:
                    self._save_partition(part)

    def delete(
        self,
        key: str | EmbeddingRef,
        model_key: str | None = None,
        archive_id: str | None = None,
        provider_id: str | None = None,
    ) -> bool:
        target_model: str | None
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
        matching = [
            entry_key
            for entry_key in list(self._entries)
            if entry_key[0] == target_archive
            and entry_key[4] == content_hash
            and (target_model is None or entry_key[2] == target_model)
            and (target_provider is None or entry_key[1] == target_provider)
        ]
        for entry_key in matching:
            entry = self._entries[entry_key]
            self._remove_entry(entry, entry_key, persist=True)
        return bool(matching)

    def clear(
        self,
        model_key: str | None = None,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
        provider_id: str | None = None,
    ) -> None:
        scope = validate_archive_id(archive_id) if archive_id is not None else None
        target_model = validate_model_key(model_key) if model_key is not None else None
        target_provider = validate_provider_id(provider_id) if provider_id is not None else None
        matching = [
            entry_key
            for entry_key in list(self._entries)
            if (scope is None or entry_key[0] == scope)
            and (target_model is None or entry_key[2] == target_model)
            and (target_provider is None or entry_key[1] == target_provider)
        ]
        for entry_key in matching:
            entry = self._entries[entry_key]
            self._remove_entry(entry, entry_key, persist=True)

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
        target_model = validate_model_key(model_key)
        scope = validate_archive_id(archive_id) if archive_id is not None else None
        target_provider = validate_provider_id(provider_id) if provider_id is not None else None
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        if filters is not None and not callable(filters):
            raise TypeError("filters must be callable or None")
        threshold = _validate_min_score(min_score)
        query = _normalize_vector(vector)
        dimension = len(query)

        scoped_partitions = [
            key
            for key in self._partitions
            if key[2] == target_model
            and (scope is None or key[0] == scope)
            and (target_provider is None or key[1] == target_provider)
        ]
        if not scoped_partitions:
            return ()
        matching = [key for key in scoped_partitions if key[3] == dimension]
        if not matching:
            dimensions = sorted({key[3] for key in scoped_partitions})
            raise ValueError(
                f"query dimension mismatch for model {target_model!r}: "
                f"expected one of {dimensions}, got {dimension}"
            )
        hits: list[VectorHit[EmbeddingRef]] = []
        for part_key in sorted(matching):
            part = self._partitions[part_key]
            hits.extend(self._search_partition(part, query, k, filters, threshold))
        hits.sort(
            key=lambda hit: (
                -hit.score,
                hit.ref.archive_id,
                hit.ref.provider_id or "",
                hit.ref.model_key,
                hit.ref.content_hash,
            )
        )
        return tuple(hits[:k])

    def list_refs(
        self,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
        provider_id: str | None = None,
    ) -> tuple[EmbeddingRef, ...]:
        scope = validate_archive_id(archive_id) if archive_id is not None else None
        provider = validate_provider_id(provider_id) if provider_id is not None else None
        return tuple(
            sorted(
                (
                    entry.ref
                    for key, entry in self._entries.items()
                    if (scope is None or key[0] == scope)
                    and (provider is None or key[1] == provider)
                ),
                key=lambda ref: (
                    ref.archive_id,
                    ref.provider_id or "",
                    ref.model_key,
                    ref.content_hash,
                ),
            )
        )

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
        vectors: (
            Mapping[str, Sequence[float]] | Mapping[EmbeddingRef, Sequence[float]] | None
        ) = None,
    ) -> None:
        pending: dict[EntryKey, _Entry] = {}
        pending_vectors: dict[EntryKey, bytes] = {}

        def add(ref: EmbeddingRef, vector: Sequence[float]) -> None:
            self._validate_ref(ref)
            if not isinstance(ref, EmbeddingRef):
                raise TypeError("rebuild entries must contain EmbeddingRef")
            values, packed = self._pack_vector(ref, vector)
            key = self._entry_key(ref)
            if key in pending:
                existing = pending[key]
                pending[key] = _Entry(ref=ref, vector=values, label=existing.label)
                pending_vectors[key] = packed
                return
            label = 0
            for existing_key, existing in pending.items():
                if self._partition_key(existing_key) == self._partition_key(key):
                    label = max(label, existing.label + 1)
            pending[key] = _Entry(ref=ref, vector=values, label=label)
            pending_vectors[key] = packed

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

        # Build completely new partitions before touching current state/files.
        new_entries = dict(pending)
        new_partitions: dict[PartitionKey, _Partition] = {}
        by_partition: dict[PartitionKey, list[EntryKey]] = {}
        for key in new_entries:
            by_partition.setdefault(self._partition_key(key), []).append(key)
        for part_key, keys in by_partition.items():
            max_label = max(new_entries[key].label for key in keys)
            max_elements = max(64, max_label + 1)
            part = _Partition(
                key=part_key,
                index=self._new_index(part_key[3], max_elements),
                max_elements=max_elements,
                label_to_key={},
                entry_keys=set(keys),
                next_label=max_label + 1,
                file_path=self._partition_path(part_key),
            )
            try:
                for key in sorted(keys):
                    entry = new_entries[key]
                    self._add_label(part.index, entry.vector, entry.label)
                    part.label_to_key[entry.label] = key
            except Exception as error:
                raise ValueError(f"cannot build hnsw partition {part_key}: {error}") from error
            new_partitions[part_key] = part

        # Clear old files that are no longer present; overwrite new ones.
        old_partitions = self._partitions
        old_entries = self._entries
        old_keys = set(old_partitions)
        for part_key in old_keys - set(new_partitions):
            old_part = old_partitions[part_key]
            old_part.file_path.unlink(missing_ok=True)
        self._entries = new_entries
        self._partitions = new_partitions
        try:
            with self._conn:
                self._conn.execute("DELETE FROM entries")
                for key, entry in new_entries.items():
                    ref = entry.ref
                    self._conn.execute(
                        "INSERT INTO entries ("
                        "archive_id, provider_id, model_key, dimension, content_hash, "
                        "source_hash, dtype, normalized, producer, created_at, vector, "
                        "object_id, object_kind, label"
                        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            key[0],
                            key[1],
                            key[2],
                            key[3],
                            key[4],
                            ref.source_hash,
                            str(ref.dtype),
                            int(ref.normalized),
                            ref.producer,
                            ref.created_at.isoformat(),
                            pending_vectors[key],
                            ref.object_id,
                            ref.object_kind,
                            entry.label,
                        ),
                    )
            for part in new_partitions.values():
                self._save_partition(part)
        except Exception:
            self._entries = old_entries
            self._partitions = old_partitions
            raise


__all__ = ["HnswUnavailableError", "HnswVectorIndex"]
