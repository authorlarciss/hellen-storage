"""Реализации портов: адаптеры к внешнему миру.

Файлы, БД, сеть. Доменных правил здесь нет — правила в beta.
"""

from __future__ import annotations

from hellen_storage.delta.public.axis_compat import AxisStorageAdapter as AxisStorageAdapter
from hellen_storage.delta.public.blob_store import FileBlobStore as FileBlobStore
from hellen_storage.delta.public.blob_store import MemoryBlobStore as MemoryBlobStore
from hellen_storage.delta.public.errors import BlobError as BlobError
from hellen_storage.delta.public.errors import BlobIntegrityError as BlobIntegrityError
from hellen_storage.delta.public.errors import BlobQuotaError as BlobQuotaError
from hellen_storage.delta.public.errors import StorageQueryError as StorageQueryError
from hellen_storage.delta.public.errors import (
    UnsupportedCapabilityError as UnsupportedCapabilityError,
)
from hellen_storage.delta.public.memory import MEMORY_CAPABILITIES as MEMORY_CAPABILITIES
from hellen_storage.delta.public.memory import MemoryStorage as MemoryStorage
from hellen_storage.delta.public.resolver import StorageResolver as StorageResolver
