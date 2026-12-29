"""Фабрика storage-бэкендов Hellen."""

from __future__ import annotations

from pathlib import Path

from hellen_axis.psi.contracts.alpha import StorageSchema

from hellen_storage.delta.public.memory import MemoryStorage
from hellen_storage.psi.contracts.alpha import IBlobStore, IStorageEngine, IVectorIndex


class StorageResolver:
    """Фабрики физических storage-бэкендов."""

    def make_memory_storage(self, schema: StorageSchema | None = None) -> IStorageEngine:
        return MemoryStorage(schema=schema)

    def make_json_storage(
        self, root: Path | str, schema: StorageSchema | None = None
    ) -> IStorageEngine:
        from hellen_storage.delta.public.json_storage import JsonStorage

        return JsonStorage(root, schema=schema)

    def make_sqlite_storage(
        self, path: Path | str, schema: StorageSchema | None = None
    ) -> IStorageEngine:
        from hellen_storage.delta.public.sqlite_storage import SqliteStorage

        return SqliteStorage(path, schema=schema)

    def make_blob_store(
        self,
        root: Path | str,
        *,
        max_blob_size: int | None = None,
        max_total_size: int | None = None,
        max_blobs: int | None = None,
    ) -> IBlobStore:
        from hellen_storage.delta.public.blob_store import FileBlobStore

        return FileBlobStore(
            root,
            max_blob_size=max_blob_size,
            max_total_size=max_total_size,
            max_blobs=max_blobs,
        )

    def make_exact_vector_index(self) -> IVectorIndex:
        from hellen_storage.psi.contracts.beta import ExactVectorIndex

        return ExactVectorIndex()

    def make_sqlite_vector_index(self, path: Path | str) -> IVectorIndex:
        from hellen_storage.psi.contracts.beta import SqliteVectorIndex

        return SqliteVectorIndex(path)

    def make_memory_blob_store(
        self,
        *,
        max_blob_size: int | None = None,
        max_total_size: int | None = None,
        max_blobs: int | None = None,
    ) -> IBlobStore:
        from hellen_storage.delta.public.blob_store import MemoryBlobStore

        return MemoryBlobStore(
            max_blob_size=max_blob_size,
            max_total_size=max_total_size,
            max_blobs=max_blobs,
        )


__all__ = ["StorageResolver"]
