"""tau/delta: compatibility adapter проходит legacy storage contract."""

from __future__ import annotations

from pathlib import Path

from hellen_axis.psi.contracts.delta import DeltaResolver
from hellen_axis.psi.contracts.iota import run_storage_contract

from hellen_storage.delta.public.axis_compat import AxisStorageAdapter
from hellen_storage.psi.contracts.alpha import IStorageEngine


async def test_adapter_implements_storage_port() -> None:
    adapter = AxisStorageAdapter(DeltaResolver().make_memory_storage())
    assert isinstance(adapter, IStorageEngine)


async def test_adapter_passes_legacy_memory_contract() -> None:
    await run_storage_contract(
        lambda schema: AxisStorageAdapter(DeltaResolver().make_memory_storage(schema))
    )


async def test_adapter_passes_legacy_json_contract(tmp_path: Path) -> None:
    await run_storage_contract(
        lambda schema: AxisStorageAdapter(
            DeltaResolver().make_json_storage(tmp_path / "json", schema)
        )
    )


async def test_adapter_passes_legacy_sqlite_contract(tmp_path: Path) -> None:
    await run_storage_contract(
        lambda schema: AxisStorageAdapter(
            DeltaResolver().make_sqlite_storage(tmp_path / "storage.sqlite3", schema)
        )
    )


async def test_adapter_implements_similarity_port() -> None:
    from hellen_storage.delta.public.axis_compat import AxisStorageAdapter
    from hellen_storage.psi.contracts.alpha import ISimilarityIndex
    from hellen_storage.psi.contracts.iota import run_similarity_index_contract

    adapter = AxisStorageAdapter(DeltaResolver().make_memory_storage())
    assert isinstance(adapter, ISimilarityIndex)
    await run_similarity_index_contract(
        lambda schema: AxisStorageAdapter(DeltaResolver().make_memory_storage(schema))
    )
