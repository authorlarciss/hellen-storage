"""tau/delta: SqliteStorage через новый storage-порт."""

from __future__ import annotations

from pathlib import Path

from hellen_storage.psi.contracts.alpha import IStorageEngine
from hellen_storage.psi.contracts.delta import StorageResolver
from hellen_storage.psi.contracts.iota import run_storage_contract


async def test_sqlite_storage_contract(tmp_path: Path) -> None:
    storage = StorageResolver().make_sqlite_storage(tmp_path / "storage.sqlite3")
    assert isinstance(storage, IStorageEngine)
    await run_storage_contract(
        lambda schema: StorageResolver().make_sqlite_storage(tmp_path / "contract.sqlite3", schema)
    )
