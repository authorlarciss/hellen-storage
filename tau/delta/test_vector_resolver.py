"""tau/delta: StorageResolver factories for vector indexes."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hellen_storage.psi.contracts.alpha import (
    EmbeddingRef,
    IVectorIndex,
)
from hellen_storage.psi.contracts.delta import StorageResolver

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def ref(name: str, archive_id: str = "legacy") -> EmbeddingRef:
    return EmbeddingRef(
        content_hash=hashlib.sha256(name.encode()).hexdigest(),
        model_key="clip@1",
        dimension=2,
        dtype="float32",
        normalized=False,
        source_hash=hashlib.sha256(f"src:{name}".encode()).hexdigest(),
        producer="test",
        created_at=NOW,
        archive_id=archive_id,
    )


def test_resolver_memory_exact_vector_index() -> None:
    resolver = StorageResolver()
    index = resolver.make_exact_vector_index()
    assert isinstance(index, IVectorIndex)
    from hellen_storage.psi.contracts.beta import ExactVectorIndex

    assert isinstance(index, ExactVectorIndex)
    item = ref("exact-a")
    index.upsert(item, (1.0, 0.0))
    assert index.search([1.0, 0.0], "clip@1")[0].ref == item
    assert index.list_refs() == (item,)
    assert index.stats().count == 1


def test_resolver_sqlite_vector_index_reopen(tmp_path: Path) -> None:
    path = tmp_path / "vectors.sqlite"
    resolver = StorageResolver()
    index: Any = resolver.make_sqlite_vector_index(path)
    assert isinstance(index, IVectorIndex)
    from hellen_storage.psi.contracts.beta import SqliteVectorIndex

    assert isinstance(index, SqliteVectorIndex)
    item = ref("sqlite-a")
    other = ref("sqlite-a", archive_id="archive-a")
    index.upsert(item, (1.0, 0.0))
    index.upsert(other, (0.0, 1.0))
    assert index.search([1.0, 0.0], "clip@1")[0].ref == item
    index.close()

    reopened: Any = resolver.make_sqlite_vector_index(path)
    assert reopened.list_refs() == (item,)
    assert reopened.list_refs(archive_id="archive-a") == (other,)
    assert reopened.search([1.0, 0.0], "clip@1")[0].ref == item
    reopened.close()
