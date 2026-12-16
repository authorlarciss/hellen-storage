"""Blob storage contract: content-addressed immutable bytes.

BlobRef — метаданные блоба. Байты адресуются по sha256 и не меняются:
повторная запись того же содержимого и media_type дедуплицируется.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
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


class IBlobStore(ABC):
    """Порт content-addressed blob storage."""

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


__all__ = [
    "BlobRef",
    "IBlobStore",
    "validate_media_type",
    "validate_sha256",
]
