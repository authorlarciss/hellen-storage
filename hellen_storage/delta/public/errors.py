"""Ошибки storage-порта: невалидный запрос и отсутствующая capability."""

from __future__ import annotations

from collections.abc import Sequence

from hellen_axis.psi.contracts.alpha import DomainError, StorageCapability


class StorageQueryError(Exception):
    """Движок получил запрос, не прошедший валидацию."""

    def __init__(self, errors: Sequence[DomainError]) -> None:
        self.errors = tuple(errors)
        super().__init__("; ".join(str(error) for error in self.errors))


class BlobError(ValueError):
    """Базовая ошибка blob storage."""


class BlobIntegrityError(BlobError):
    """Содержимое или метаданные блоба не прошли проверку."""


class BlobQuotaError(BlobError):
    """Запись блоба превышает настроенную квоту."""


class UnsupportedCapabilityError(RuntimeError):
    """Запрошена операция, которой у backend нет."""

    def __init__(self, capability: StorageCapability) -> None:
        self.capability = capability
        super().__init__(f"backend does not support {capability.value!r}")


__all__ = [
    "BlobError",
    "BlobIntegrityError",
    "BlobQuotaError",
    "StorageQueryError",
    "UnsupportedCapabilityError",
]
