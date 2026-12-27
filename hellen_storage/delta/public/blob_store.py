"""Blob storage implementations: memory и filesystem (data_dir/blobs)."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import tempfile
from pathlib import Path

from hellen_storage.delta.public.errors import (
    BlobIntegrityError,
    BlobQuotaError,
)
from hellen_storage.psi.contracts.alpha import (
    BlobRef,
    BlobStats,
    IBlobStore,
    validate_media_type,
    validate_sha256,
)

_JSON_ENCODING = "utf-8"


def _validate_limits(
    *,
    max_blob_size: int | None,
    max_total_size: int | None,
    max_blobs: int | None,
) -> None:
    for name, value in (
        ("max_blob_size", max_blob_size),
        ("max_total_size", max_total_size),
        ("max_blobs", max_blobs),
    ):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer or None")


def _normalize_bytes(data: bytes) -> bytes:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("blob data must be bytes-like")
    return bytes(data)


def _meta_bytes(ref: BlobRef) -> bytes:
    payload = {
        "sha256": ref.sha256,
        "media_type": ref.media_type,
        "size": ref.size,
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True).encode(_JSON_ENCODING)


def _ref_from_json(raw: bytes, expected_sha256: str) -> BlobRef:
    try:
        payload = json.loads(raw.decode(_JSON_ENCODING))
        if not isinstance(payload, dict):
            raise ValueError("metadata must be an object")
        sha256 = payload.get("sha256")
        media_type = payload.get("media_type")
        size = payload.get("size")
        if not isinstance(sha256, str) or not isinstance(media_type, str):
            raise ValueError("metadata sha256/media_type must be strings")
        if isinstance(size, bool) or not isinstance(size, int):
            raise ValueError("metadata size must be an integer")
        ref = BlobRef(sha256=sha256, media_type=media_type, size=size)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise BlobIntegrityError(f"corrupt blob metadata for {expected_sha256}: {error}") from error
    if ref.sha256 != expected_sha256:
        raise BlobIntegrityError(
            f"blob metadata hash mismatch: expected {expected_sha256}, got {ref.sha256}"
        )
    return ref


class MemoryBlobStore(IBlobStore):
    """Content-addressed blobs in memory."""

    def __init__(
        self,
        *,
        max_blob_size: int | None = None,
        max_total_size: int | None = None,
        max_blobs: int | None = None,
    ) -> None:
        _validate_limits(
            max_blob_size=max_blob_size,
            max_total_size=max_total_size,
            max_blobs=max_blobs,
        )
        self._max_blob_size = max_blob_size
        self._max_total_size = max_total_size
        self._max_blobs = max_blobs
        self._blobs: dict[str, tuple[BlobRef, bytes]] = {}

    async def put(self, data: bytes, media_type: str) -> BlobRef:
        raw = _normalize_bytes(data)
        normalized_media_type = validate_media_type(media_type)
        if self._max_blob_size is not None and len(raw) > self._max_blob_size:
            raise BlobQuotaError(
                f"blob size {len(raw)} exceeds max_blob_size {self._max_blob_size}"
            )
        sha256 = hashlib.sha256(raw).hexdigest()
        existing = self._blobs.get(sha256)
        if existing is not None:
            ref, _ = existing
            if ref.media_type != normalized_media_type:
                raise BlobIntegrityError(
                    f"blob {sha256} already exists with media_type {ref.media_type!r}"
                )
            return ref
        if self._max_blobs is not None and len(self._blobs) >= self._max_blobs:
            raise BlobQuotaError(
                f"blob count {len(self._blobs)} exceeds max_blobs {self._max_blobs}"
            )
        total = sum(ref.size for ref, _ in self._blobs.values())
        if self._max_total_size is not None and total + len(raw) > self._max_total_size:
            raise BlobQuotaError(
                f"total blob size {total + len(raw)} exceeds max_total_size {self._max_total_size}"
            )
        ref = BlobRef(sha256=sha256, media_type=normalized_media_type, size=len(raw))
        self._blobs[sha256] = (ref, raw)
        return ref

    async def get(self, sha256: str) -> bytes | None:
        key = validate_sha256(sha256)
        existing = self._blobs.get(key)
        return None if existing is None else existing[1]

    async def has(self, sha256: str) -> bool:
        key = validate_sha256(sha256)
        return key in self._blobs

    async def stat(self, sha256: str) -> BlobRef | None:
        key = validate_sha256(sha256)
        existing = self._blobs.get(key)
        return None if existing is None else existing[0]

    async def delete(self, sha256: str) -> bool:
        key = validate_sha256(sha256)
        return self._blobs.pop(key, None) is not None

    async def list_refs(self) -> tuple[BlobRef, ...]:
        return tuple(sorted((ref for ref, _ in self._blobs.values()), key=lambda ref: ref.sha256))

    async def stats(self) -> BlobStats:
        return BlobStats(
            count=len(self._blobs),
            total_bytes=sum(ref.size for ref, _ in self._blobs.values()),
            max_blob_size=self._max_blob_size,
            max_total_size=self._max_total_size,
            max_blobs=self._max_blobs,
        )

    async def count(self) -> int:
        return len(self._blobs)


class FileBlobStore(IBlobStore):
    """Content-addressed blobs under `root/blobs` with atomic writes."""

    def __init__(
        self,
        root: Path | str,
        *,
        max_blob_size: int | None = None,
        max_total_size: int | None = None,
        max_blobs: int | None = None,
    ) -> None:
        _validate_limits(
            max_blob_size=max_blob_size,
            max_total_size=max_total_size,
            max_blobs=max_blobs,
        )
        self._root = Path(root)
        self._blobs_dir = self._root / "blobs"
        self._max_blob_size = max_blob_size
        self._max_total_size = max_total_size
        self._max_blobs = max_blobs
        self._ensure_dir()

    @property
    def root(self) -> Path:
        return self._root

    @property
    def blobs_dir(self) -> Path:
        return self._blobs_dir

    def _ensure_dir(self) -> None:
        created = not self._blobs_dir.exists()
        self._blobs_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        if created:
            os.chmod(self._blobs_dir, 0o700)

    def _content_path(self, sha256: str) -> Path:
        key = validate_sha256(sha256)
        return self._blobs_dir / f"{key}.bin"

    def _meta_path(self, sha256: str) -> Path:
        key = validate_sha256(sha256)
        return self._blobs_dir / f"{key}.json"

    @staticmethod
    def _atomic_write(path: Path, data: bytes) -> None:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def _read_verified(self, sha256: str) -> tuple[BlobRef, bytes] | None:
        key = validate_sha256(sha256)
        content_path = self._blobs_dir / f"{key}.bin"
        meta_path = self._blobs_dir / f"{key}.json"
        if content_path.is_symlink() or meta_path.is_symlink():
            raise BlobIntegrityError(f"refusing to read symlink for blob {key}")
        content_exists = content_path.exists()
        meta_exists = meta_path.exists()
        if not content_exists and not meta_exists:
            return None
        if not content_exists or not meta_exists:
            raise BlobIntegrityError(f"incomplete blob {key}: content or metadata is missing")
        try:
            raw = content_path.read_bytes()
            meta_raw = meta_path.read_bytes()
        except OSError as error:
            raise BlobIntegrityError(f"cannot read blob {key}: {error}") from error
        ref = _ref_from_json(meta_raw, key)
        if len(raw) != ref.size:
            raise BlobIntegrityError(
                f"blob {key} size mismatch: metadata {ref.size}, actual {len(raw)}"
            )
        actual_sha256 = hashlib.sha256(raw).hexdigest()
        if actual_sha256 != key:
            raise BlobIntegrityError(f"blob {key} sha256 mismatch: actual {actual_sha256}")
        return ref, raw

    def _candidate_keys(self) -> tuple[str, ...]:
        if not self._blobs_dir.exists():
            return ()
        keys: list[str] = []
        for path in self._blobs_dir.glob("*.bin"):
            if path.is_symlink() or not path.is_file():
                continue
            try:
                key = validate_sha256(path.name.removesuffix(".bin"))
            except ValueError:
                continue
            keys.append(key)
        return tuple(sorted(keys))

    def _current_usage(self) -> tuple[int, int]:
        total = 0
        count = 0
        for key in self._candidate_keys():
            path = self._blobs_dir / f"{key}.bin"
            try:
                total += path.stat().st_size
            except FileNotFoundError:
                continue
            count += 1
        return total, count

    def _atomic_delete(self, sha256: str) -> bool:
        key = validate_sha256(sha256)
        content_path = self._blobs_dir / f"{key}.bin"
        meta_path = self._blobs_dir / f"{key}.json"
        if content_path.is_symlink() or meta_path.is_symlink():
            raise BlobIntegrityError(f"refusing to delete symlink for blob {key}")
        content_existed = content_path.exists()
        existing = [path for path in (content_path, meta_path) if path.exists()]
        if not existing:
            return False
        moved: list[tuple[Path, Path]] = []
        try:
            for path in existing:
                tombstone = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
                os.replace(path, tombstone)
                moved.append((path, tombstone))
        except BaseException:
            for original, tombstone in reversed(moved):
                os.replace(tombstone, original)
            raise
        for _, tombstone in moved:
            tombstone.unlink(missing_ok=True)
        return content_existed

    async def put(self, data: bytes, media_type: str) -> BlobRef:
        raw = _normalize_bytes(data)
        normalized_media_type = validate_media_type(media_type)
        if self._max_blob_size is not None and len(raw) > self._max_blob_size:
            raise BlobQuotaError(
                f"blob size {len(raw)} exceeds max_blob_size {self._max_blob_size}"
            )
        sha256 = hashlib.sha256(raw).hexdigest()
        self._ensure_dir()
        existing = self._read_verified(sha256)
        if existing is not None:
            ref, _ = existing
            if ref.media_type != normalized_media_type:
                raise BlobIntegrityError(
                    f"blob {sha256} already exists with media_type {ref.media_type!r}"
                )
            return ref
        total, count = self._current_usage()
        if self._max_blobs is not None and count >= self._max_blobs:
            raise BlobQuotaError(f"blob count {count} exceeds max_blobs {self._max_blobs}")
        if self._max_total_size is not None and total + len(raw) > self._max_total_size:
            raise BlobQuotaError(
                f"total blob size {total + len(raw)} exceeds max_total_size {self._max_total_size}"
            )
        ref = BlobRef(sha256=sha256, media_type=normalized_media_type, size=len(raw))
        content_path = self._blobs_dir / f"{sha256}.bin"
        meta_path = self._blobs_dir / f"{sha256}.json"
        self._atomic_write(content_path, raw)
        try:
            self._atomic_write(meta_path, _meta_bytes(ref))
        except BaseException:
            content_path.unlink(missing_ok=True)
            raise
        return ref

    async def get(self, sha256: str) -> bytes | None:
        loaded = self._read_verified(sha256)
        return None if loaded is None else loaded[1]

    async def has(self, sha256: str) -> bool:
        return self._read_verified(sha256) is not None

    async def stat(self, sha256: str) -> BlobRef | None:
        loaded = self._read_verified(sha256)
        return None if loaded is None else loaded[0]

    async def list_refs(self) -> tuple[BlobRef, ...]:
        refs: list[BlobRef] = []
        for key in self._candidate_keys():
            loaded = self._read_verified(key)
            if loaded is not None:
                refs.append(loaded[0])
        return tuple(refs)

    async def stats(self) -> BlobStats:
        refs = await self.list_refs()
        return BlobStats(
            count=len(refs),
            total_bytes=sum(ref.size for ref in refs),
            max_blob_size=self._max_blob_size,
            max_total_size=self._max_total_size,
            max_blobs=self._max_blobs,
        )

    async def delete(self, sha256: str) -> bool:
        return self._atomic_delete(sha256)

    async def count(self) -> int:
        return len(self._candidate_keys())


__all__ = ["FileBlobStore", "MemoryBlobStore"]
