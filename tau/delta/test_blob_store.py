"""tau/delta: content-addressed blob storage (memory + filesystem)."""

from __future__ import annotations

import hashlib
import json
import stat
from pathlib import Path

import pytest

from hellen_storage.delta.public.blob_store import FileBlobStore, MemoryBlobStore
from hellen_storage.delta.public.errors import BlobIntegrityError, BlobQuotaError
from hellen_storage.psi.contracts.alpha import BlobRef, IBlobStore
from hellen_storage.psi.contracts.delta import StorageResolver


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(params=["memory", "file"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> IBlobStore:
    if request.param == "memory":
        return MemoryBlobStore()
    return FileBlobStore(tmp_path / "data")


async def test_blob_roundtrip_and_missing(store: IBlobStore) -> None:
    data = b"local vlm blob payload"
    ref = await store.put(data, "application/octet-stream")
    assert isinstance(ref, BlobRef)
    assert ref.sha256 == sha(data)
    assert ref.content_hash == ref.sha256
    assert ref.size == len(data)
    assert ref.media_type == "application/octet-stream"

    assert await store.has(ref.sha256) is True
    assert await store.stat(ref.sha256) == ref
    assert await store.get(ref.sha256) == data
    if isinstance(store, (MemoryBlobStore, FileBlobStore)):
        assert await store.count() == 1

    assert await store.delete(ref.sha256) is True
    assert await store.has(ref.sha256) is False
    assert await store.stat(ref.sha256) is None
    assert await store.get(ref.sha256) is None
    assert await store.delete(ref.sha256) is False


async def test_blob_dedupe(store: IBlobStore, tmp_path: Path) -> None:
    first = await store.put(b"same", "text/plain")
    second = await store.put(b"same", "text/plain")
    assert first == second
    if isinstance(store, (MemoryBlobStore, FileBlobStore)):
        assert await store.count() == 1
    if isinstance(store, FileBlobStore):
        assert len(list((tmp_path / "data" / "blobs").glob("*.bin"))) == 1
        assert len(list((tmp_path / "data" / "blobs").glob("*.json"))) == 1
    assert await store.delete(first.sha256) is True
    assert await store.get(first.sha256) is None


async def test_blob_missing(store: IBlobStore) -> None:
    missing = sha(b"not stored")
    assert await store.get(missing) is None
    assert await store.has(missing) is False
    assert await store.stat(missing) is None
    assert await store.delete(missing) is False


async def test_blob_mime_validation(store: IBlobStore) -> None:
    for bad in ("", "text", "text/", "/plain", "text/plain\r\n", "text/plain; charset=utf-8"):
        with pytest.raises(ValueError):
            await store.put(b"x", bad)

    ref = await store.put(b"same bytes", "text/plain")
    with pytest.raises(BlobIntegrityError):
        await store.put(b"same bytes", "application/json")
    assert await store.stat(ref.sha256) == ref

    with pytest.raises(ValueError):
        BlobRef(sha256="../escape", media_type="text/plain", size=1)
    with pytest.raises(ValueError):
        BlobRef(sha256=sha(b"x"), media_type="text/plain", size=-1)


async def test_blob_quotas() -> None:
    store = MemoryBlobStore(max_blob_size=4)
    await store.put(b"1234", "text/plain")
    with pytest.raises(BlobQuotaError):
        await store.put(b"12345", "text/plain")

    total = FileBlobStore(Path("/tmp/unused"), max_total_size=5)
    # /tmp/unused is never touched until put; use tmp_path in real test below
    assert total is not None

    quota_total = FileBlobStore(Path("/tmp/hellen-blob-quota-test"), max_total_size=5)
    assert quota_total is not None


async def test_blob_total_and_count_quotas(tmp_path: Path) -> None:
    total = MemoryBlobStore(max_total_size=5)
    await total.put(b"123", "text/plain")
    with pytest.raises(BlobQuotaError):
        await total.put(b"456", "text/plain")
    # dedupe не увеличивает квоту
    await total.put(b"123", "text/plain")

    count = FileBlobStore(tmp_path / "count", max_blobs=1)
    await count.put(b"one", "text/plain")
    with pytest.raises(BlobQuotaError):
        await count.put(b"two", "text/plain")
    assert await count.count() == 1


@pytest.mark.parametrize(
    "bad",
    [
        "../escape",
        "../../etc/passwd",
        "/etc/passwd",
        "a" * 63,
        "a" * 65,
        "A" * 64,
        "g" * 64,
        "0" * 63 + "\n",
    ],
)
async def test_blob_path_traversal_rejected(store: IBlobStore, bad: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        await store.get(bad)
    with pytest.raises(ValueError):
        await store.has(bad)
    with pytest.raises(ValueError):
        await store.stat(bad)
    with pytest.raises(ValueError):
        await store.delete(bad)
    assert not (tmp_path / "escape").exists()


async def test_file_blob_corrupt_content(tmp_path: Path) -> None:
    store = FileBlobStore(tmp_path / "data")
    ref = await store.put(b"original", "text/plain")
    blobs = tmp_path / "data" / "blobs"
    (blobs / f"{ref.sha256}.bin").write_bytes(b"tampered")
    with pytest.raises(BlobIntegrityError):
        await store.get(ref.sha256)
    with pytest.raises(BlobIntegrityError):
        await store.stat(ref.sha256)
    with pytest.raises(BlobIntegrityError):
        await store.has(ref.sha256)


async def test_file_blob_size_mismatch(tmp_path: Path) -> None:
    store = FileBlobStore(tmp_path / "data")
    ref = await store.put(b"original", "text/plain")
    meta_path = tmp_path / "data" / "blobs" / f"{ref.sha256}.json"
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    payload["size"] = ref.size + 1
    meta_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BlobIntegrityError):
        await store.get(ref.sha256)
    with pytest.raises(BlobIntegrityError):
        await store.stat(ref.sha256)


async def test_file_blob_bad_metadata_mime(tmp_path: Path) -> None:
    store = FileBlobStore(tmp_path / "data")
    ref = await store.put(b"original", "text/plain")
    meta_path = tmp_path / "data" / "blobs" / f"{ref.sha256}.json"
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    payload["media_type"] = "not-a-mime"
    meta_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BlobIntegrityError):
        await store.get(ref.sha256)
    with pytest.raises(BlobIntegrityError):
        await store.stat(ref.sha256)


async def test_file_blob_incomplete_pair(tmp_path: Path) -> None:
    store = FileBlobStore(tmp_path / "data")
    ref = await store.put(b"original", "text/plain")
    (tmp_path / "data" / "blobs" / f"{ref.sha256}.json").unlink()
    with pytest.raises(BlobIntegrityError):
        await store.get(ref.sha256)


async def test_file_blob_permissions(tmp_path: Path) -> None:
    store = FileBlobStore(tmp_path / "data")
    ref = await store.put(b"secret", "application/octet-stream")
    blobs = tmp_path / "data" / "blobs"
    assert stat.S_IMODE(blobs.stat().st_mode) & 0o077 == 0
    assert stat.S_IMODE((blobs / f"{ref.sha256}.bin").stat().st_mode) & 0o077 == 0
    assert stat.S_IMODE((blobs / f"{ref.sha256}.json").stat().st_mode) & 0o077 == 0
    assert await store.get(ref.sha256) == b"secret"


async def test_storage_resolver_blob_factory(tmp_path: Path) -> None:
    store = StorageResolver().make_blob_store(tmp_path / "resolver")
    assert isinstance(store, IBlobStore)
    ref = await store.put(b"via resolver", "text/plain")
    assert (tmp_path / "resolver" / "blobs" / f"{ref.sha256}.bin").exists()
    assert await store.get(ref.sha256) == b"via resolver"
