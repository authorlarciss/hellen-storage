"""Blob storage contract: content-addressed immutable bytes.

BlobRef — метаданные блоба. Байты адресуются по sha256 и не меняются:
повторная запись того же содержимого и media_type дедуплицируется.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_MEDIA_TYPE_RE = re.compile(r"[A-Za-z0-9!#$&^_.+-]+/[A-Za-z0-9!#$&^_.+-]+")


def validate_sha256(value: str) -> str:
    """Проверить canonical lowercase sha256 и вернуть его."""
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError("sha256 must be 64 lowercase hex characters")
    return value


def validate_media_type(value: str) -> str:
    """Проверить простой media type вида `image/png`."""
    if not isinstance(value, str) or _MEDIA_TYPE_RE.fullmatch(value) is None:
        raise ValueError(f"invalid media_type {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class BlobRef:
    """Метаданные content-addressed блоба."""

    sha256: str
    media_type: str
    size: int

    def __post_init__(self) -> None:
        validate_sha256(self.sha256)
        validate_media_type(self.media_type)
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise ValueError("blob size must be a non-negative integer")

    @property
    def content_hash(self) -> str:
        """Алиас для совместимости с terminology artifacts."""
        return self.sha256


@dataclass(frozen=True, slots=True)
class BlobStats:
    """Инвентарь и лимиты blob store."""

    count: int
    total_bytes: int
    max_blob_size: int | None = None
    max_total_size: int | None = None
    max_blobs: int | None = None

    @property
    def blob_count(self) -> int:
        return self.count

    @property
    def total_size(self) -> int:
        return self.total_bytes

    @property
    def used_bytes(self) -> int:
        return self.total_bytes

    @property
    def usage(self) -> int:
        return self.total_bytes


@dataclass(frozen=True, slots=True)
class BlobGcReport:
    """Отчёт garbage collection блобов."""

    scanned: int
    deleted: int
    skipped: int
    bytes_freed: int
    dry_run: bool = False
    candidates: int = 0

    @property
    def would_delete(self) -> int:
        return self.candidates


#: Короткий алиас для внешних вызовов.
GcReport = BlobGcReport


class IBlobStore(ABC):
    """Порт content-addressed blob storage.

    `list_refs`/`stats`/`gc` имеют консервативные default-реализации,
    чтобы старые custom-хранилища не ломались при добавлении inventory/GC.
    """

    @abstractmethod
    async def put(self, data: bytes, media_type: str) -> BlobRef: ...

    @abstractmethod
    async def get(self, sha256: str) -> bytes | None: ...

    @abstractmethod
    async def has(self, sha256: str) -> bool: ...

    @abstractmethod
    async def stat(self, sha256: str) -> BlobRef | None: ...

    @abstractmethod
    async def delete(self, sha256: str) -> bool: ...

    async def list_refs(self) -> tuple[BlobRef, ...]:
        """Список блобов; legacy custom store по умолчанию пуст."""
        return ()

    async def stats(self) -> BlobStats:
        """Безопасный default для legacy custom store."""
        refs = await self.list_refs()
        return BlobStats(count=len(refs), total_bytes=sum(ref.size for ref in refs))

    async def gc(
        self,
        protected_hashes: Iterable[str] = (),
        dry_run: bool = False,
    ) -> BlobGcReport:
        """Удалить незащищённые блобы; default работает через list_refs/delete."""
        protected = {validate_sha256(item) for item in protected_hashes}
        refs = await self.list_refs()
        scanned = len(refs)
        skipped = sum(1 for ref in refs if ref.sha256 in protected)
        candidates = scanned - skipped
        if dry_run:
            return BlobGcReport(
                scanned=scanned,
                deleted=0,
                skipped=skipped,
                bytes_freed=0,
                dry_run=True,
                candidates=candidates,
            )
        deleted = 0
        bytes_freed = 0
        for ref in refs:
            if ref.sha256 in protected:
                continue
            if await self.delete(ref.sha256):
                deleted += 1
                bytes_freed += ref.size
        return BlobGcReport(
            scanned=scanned,
            deleted=deleted,
            skipped=skipped,
            bytes_freed=bytes_freed,
            dry_run=False,
            candidates=candidates,
        )


__all__ = [
    "BlobGcReport",
    "BlobRef",
    "BlobStats",
    "GcReport",
    "IBlobStore",
    "validate_media_type",
    "validate_sha256",
]
