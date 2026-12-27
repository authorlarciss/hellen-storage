"""tau/delta: blob inventory, stats и GC."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from hellen_storage.delta.public.blob_store import FileBlobStore, MemoryBlobStore
from hellen_storage.delta.public.errors import BlobQuotaError
from hellen_storage.psi.contracts.alpha import (
    BlobRef,
    BlobStats,
    GcReport,
    IBlobStore,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(params=["memory", "file"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> IBlobStore:
    if request.param == "memory":
        return MemoryBlobStore()
    return FileBlobStore(tmp_path / "data")


async def test_inventory_list_and_stats(store: IBlobStore, tmp_path: Path) -> None:
    one = await store.put(b"one", "text/plain")
    two = await store.put(b"two", "text/plain")
    refs = await store.list_refs()
    assert refs == tuple(sorted((one, two), key=lambda ref: ref.sha256))
    stats = await store.stats()
    assert isinstance(stats, BlobStats)
    assert stats.count == 2
    assert stats.blob_count == 2
    assert stats.total_bytes == 6
    assert stats.used_bytes == 6
    assert stats.usage == 6

    if isinstance(store, FileBlobStore):
        reopened = FileBlobStore(tmp_path / "data")
        assert await reopened.list_refs() == refs
        assert await reopened.stats() == stats


async def test_gc_protected_memory() -> None:
    store = MemoryBlobStore()
    keep = await store.put(b"keep", "text/plain")
    drop1 = await store.put(b"drop-one", "text/plain")
    drop2 = await store.put(b"drop-two", "text/plain")

    dry = await store.gc(protected_hashes={keep.sha256}, dry_run=True)
    assert isinstance(dry, GcReport)
    assert dry.scanned == 3
    assert dry.deleted == 0
    assert dry.skipped == 1
    assert dry.bytes_freed == 0
    assert dry.dry_run is True
    assert dry.candidates == 2
    assert dry.would_delete == 2
    assert await store.count() == 3

    report = await store.gc(protected_hashes={keep.sha256})
    assert report.scanned == 3
    assert report.deleted == 2
    assert report.skipped == 1
    assert report.bytes_freed == drop1.size + drop2.size
    assert report.dry_run is False
    assert await store.stat(keep.sha256) == keep
    assert await store.stat(drop1.sha256) is None
    assert await store.stat(drop2.sha256) is None
    assert await store.count() == 1
    stats = await store.stats()
    assert stats.count == 1 and stats.total_bytes == keep.size


async def test_gc_file_protected_dry_run_and_foreign_files(tmp_path: Path) -> None:
    root = tmp_path / "data"
    store = FileBlobStore(root)
    keep = await store.put(b"keep", "text/plain")
    drop = await store.put(b"drop", "text/plain")
    blobs = root / "blobs"
    foreign = blobs / "notes.txt"
    foreign_bin = blobs / "foreign.bin"
    foreign_tmp = blobs / ".keep.tmp"
    foreign.write_bytes(b"foreign")
    foreign_bin.write_bytes(b"also foreign")
    foreign_tmp.write_bytes(b"temp foreign")

    dry = await store.gc(protected_hashes={keep.sha256}, dry_run=True)
    assert dry.deleted == 0 and dry.bytes_freed == 0
    assert dry.skipped == 1
    assert await store.has(drop.sha256) is True

    report = await store.gc(protected_hashes={keep.sha256})
    assert report.scanned == 2
    assert report.deleted == 1
    assert report.skipped == 1
    assert report.bytes_freed == drop.size
    assert await store.stat(keep.sha256) == keep
    assert await store.stat(drop.sha256) is None
    assert foreign.read_bytes() == b"foreign"
    assert foreign_bin.read_bytes() == b"also foreign"
    assert foreign_tmp.read_bytes() == b"temp foreign"
    assert await store.list_refs() == (keep,)
    assert (await store.stats()).count == 1

    reopened = FileBlobStore(root)
    assert await reopened.list_refs() == (keep,)
    assert await reopened.get(keep.sha256) == b"keep"


async def test_gc_updates_quotas_memory() -> None:
    store = MemoryBlobStore(max_blobs=2)
    one = await store.put(b"one", "text/plain")
    await store.put(b"two", "text/plain")
    with pytest.raises(BlobQuotaError):
        await store.put(b"three", "text/plain")
    report = await store.gc(protected_hashes={one.sha256})
    assert report.deleted == 1
    three = await store.put(b"three", "text/plain")
    assert await store.stat(three.sha256) == three
    assert (await store.stats()).count == 2


async def test_gc_updates_quotas_file(tmp_path: Path) -> None:
    store = FileBlobStore(tmp_path / "data", max_blobs=2, max_total_size=8)
    one = await store.put(b"one", "text/plain")
    two = await store.put(b"two", "text/plain")
    with pytest.raises(BlobQuotaError):
        await store.put(b"three", "text/plain")
    report = await store.gc(protected_hashes={one.sha256})
    assert report.deleted == 1
    assert report.bytes_freed == two.size
    three = await store.put(b"three", "text/plain")
    assert await store.stat(three.sha256) == three
    stats = await store.stats()
    assert stats.count == 2
    assert stats.total_bytes == one.size + three.size


async def test_gc_rejects_invalid_protected_hash(store: IBlobStore) -> None:
    with pytest.raises(ValueError):
        await store.gc(protected_hashes={"../escape"})


async def test_custom_store_gets_non_breaking_defaults() -> None:
    class CustomStore(IBlobStore):
        async def put(self, data: bytes, media_type: str) -> BlobRef:
            raise NotImplementedError

        async def get(self, sha256: str) -> bytes | None:
            return None

        async def has(self, sha256: str) -> bool:
            return False

        async def stat(self, sha256: str) -> BlobRef | None:
            return None

        async def delete(self, sha256: str) -> bool:
            return False

    custom = CustomStore()
    assert await custom.list_refs() == ()
    assert await custom.stats() == BlobStats(count=0, total_bytes=0)
    report = await custom.gc(dry_run=True)
    assert report.scanned == 0 and report.deleted == 0 and report.bytes_freed == 0
