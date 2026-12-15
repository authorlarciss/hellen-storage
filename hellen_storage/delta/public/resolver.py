"""Фабрика storage-бэкендов Hellen."""

from __future__ import annotations

from pathlib import Path

from hellen_axis.psi.contracts.alpha import StorageSchema

from hellen_storage.delta.public.memory import MemoryStorage
from hellen_storage.psi.contracts.alpha import IStorageEngine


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


__all__ = ["StorageResolver"]
