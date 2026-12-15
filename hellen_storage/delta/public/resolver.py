"""Фабрика storage-бэкендов Hellen."""

from __future__ import annotations

from hellen_axis.psi.contracts.alpha import StorageSchema

from hellen_storage.delta.public.memory import MemoryStorage
from hellen_storage.psi.contracts.alpha import IStorageEngine


class StorageResolver:
    """Фабрики физических storage-бэкендов."""

    def make_memory_storage(self, schema: StorageSchema | None = None) -> IStorageEngine:
        return MemoryStorage(schema=schema)


__all__ = ["StorageResolver"]
