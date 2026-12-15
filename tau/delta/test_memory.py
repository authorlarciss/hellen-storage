"""tau/delta: MemoryStorage через новый storage-порт и свой contract-kit."""

from __future__ import annotations

from hellen_storage.psi.contracts.alpha import (
    IReferenceIndex,
    ISimilarityIndex,
    IStorageEngine,
)
from hellen_storage.psi.contracts.delta import MemoryStorage, StorageResolver
from hellen_storage.psi.contracts.iota import (
    run_policy_contract,
    run_reference_index_contract,
    run_similarity_index_contract,
    run_storage_contract,
)


async def test_memory_implements_new_ports() -> None:
    storage = MemoryStorage()
    assert isinstance(storage, IStorageEngine)
    assert isinstance(storage, IReferenceIndex)
    assert isinstance(storage, ISimilarityIndex)


async def test_memory_storage_contract() -> None:
    await run_storage_contract(lambda schema: StorageResolver().make_memory_storage(schema))


async def test_memory_policy_contract() -> None:
    await run_policy_contract(lambda schema: StorageResolver().make_memory_storage(schema))


async def test_memory_reference_contract() -> None:
    await run_reference_index_contract(lambda schema: StorageResolver().make_memory_storage(schema))


async def test_memory_similarity_contract() -> None:
    await run_similarity_index_contract(
        lambda schema: StorageResolver().make_memory_storage(schema)
    )
