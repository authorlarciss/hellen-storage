"""tau/beta: SqliteVectorIndex persistence, archive scope and corruption."""

from __future__ import annotations

import hashlib
import math
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from hellen_storage.psi.contracts.alpha import (
    DEFAULT_ARCHIVE_ID,
    EmbeddingRef,
    IVectorIndex,
    VectorIndexStats,
)
from hellen_storage.psi.contracts.beta import SqliteVectorIndex

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def ref(
    name: str,
    *,
    archive_id: str = DEFAULT_ARCHIVE_ID,
    model_key: str = "clip@1",
    dimension: int = 2,
    source_hash: str | None = None,
    object_id: str | None = None,
    object_kind: str | None = None,
    provider_id: str | None = None,
) -> EmbeddingRef:
    return EmbeddingRef(
        content_hash=hashlib.sha256(name.encode()).hexdigest(),
        model_key=model_key,
        dimension=dimension,
        dtype="float32",
        normalized=False,
        source_hash=source_hash or hashlib.sha256(f"src:{name}".encode()).hexdigest(),
        producer="test",
        created_at=NOW,
        archive_id=archive_id,
        object_id=object_id,
        object_kind=object_kind,
        provider_id=provider_id,
    )


def open_index(path: Path) -> SqliteVectorIndex:
    return SqliteVectorIndex(path)


def test_implements_interface_context_reopen_search(tmp_path: Path) -> None:
    path = tmp_path / "vectors.sqlite"
    index = SqliteVectorIndex(path)
    protocol: IVectorIndex = index
    assert isinstance(protocol, IVectorIndex)
    assert index.stats() == VectorIndexStats(count=0, models=0)

    a = ref("a")
    b = ref("b")
    c = ref("c")
    index.upsert(a, (1.0, 0.0))
    index.upsert(b, (0.0, 1.0))
    index.upsert(c, (0.6, 0.8))

    hits = index.search([1.0, 0.0], "clip@1")
    assert [hit.ref.content_hash for hit in hits] == [
        a.content_hash,
        c.content_hash,
        b.content_hash,
    ]
    assert math.isclose(hits[0].score, 1.0, abs_tol=1e-5)
    assert math.isclose(hits[1].score, 0.6, abs_tol=1e-5)
    assert math.isclose(hits[2].score, 0.0, abs_tol=1e-5)
    assert len(index.search([1.0, 0.0], "clip@1", k=2)) == 2
    assert len(index.search([1.0, 0.0], "clip@1", min_score=0.9)) == 1
    assert (
        len(
            index.search(
                [1.0, 0.0], "clip@1", filters=lambda item: item.content_hash == b.content_hash
            )
        )
        == 1
    )

    stats = index.stats()
    assert stats.count == 3
    assert stats.models == 1
    assert stats.model_keys == ("clip@1",)
    assert stats.dimensions == (2,)
    assert stats.archives == ("legacy",)
    index.close()

    reopened = SqliteVectorIndex(path)
    assert [item.content_hash for item in reopened.list_refs()] == sorted(
        [a.content_hash, b.content_hash, c.content_hash]
    )
    assert reopened.stats().count == 3
    assert reopened.search([1.0, 0.0], "clip@1")[0].ref == a
    reopened.close()


def test_context_manager_persists(tmp_path: Path) -> None:
    path = tmp_path / "vectors.sqlite"
    a = ref("ctx")
    with SqliteVectorIndex(path) as index:
        assert isinstance(index, IVectorIndex)
        index.upsert(a, (1.0, 0.0))
    with SqliteVectorIndex(path) as index:
        assert index.list_refs() == (a,)
        assert index.search([1.0, 0.0], "clip@1")[0].ref == a


def test_archive_default_all_and_duplicate_raw_content(tmp_path: Path) -> None:
    with SqliteVectorIndex(tmp_path / "vectors.sqlite") as index:
        legacy = ref("same", archive_id="legacy")
        other = ref("same", archive_id="archive-a")
        assert legacy.content_hash == other.content_hash
        index.upsert(legacy, (1.0, 0.0))
        index.upsert(other, (0.0, 1.0))

        assert index.list_refs() == (legacy,)
        assert index.list_refs(archive_id="archive-a") == (other,)
        assert [item.archive_id for item in index.list_refs(archive_id=None)] == [
            "archive-a",
            "legacy",
        ]
        assert index.search([1.0, 0.0], "clip@1")[0].ref == legacy
        assert index.search([1.0, 0.0], "clip@1", archive_id="archive-a")[0].ref == other
        all_hits = index.search([1.0, 0.0], "clip@1", archive_id=None)
        assert [hit.ref.archive_id for hit in all_hits] == ["legacy", "archive-a"]
        assert index.stats(archive_id="archive-a").count == 1
        assert index.stats(archive_id=None).archives == ("archive-a", "legacy")
        assert index.stats(archive_id="archive-b").count == 0

        assert index.delete(other.content_hash, archive_id="archive-a") is True
        assert index.list_refs(archive_id=None) == (legacy,)
        assert index.delete(legacy.content_hash) is True
        assert index.list_refs(archive_id=None) == ()


def test_model_and_dimension_isolation(tmp_path: Path) -> None:
    with SqliteVectorIndex(tmp_path / "vectors.sqlite") as index:
        a = ref("a", model_key="m1@1")
        b = ref("b", model_key="m2@1", dimension=3)
        index.upsert(a, (1.0, 0.0))
        index.upsert(b, (0.0, 1.0, 0.0))
        assert index.search([1.0, 0.0], "m1@1")[0].ref == a
        assert index.search([0.0, 1.0, 0.0], "m2@1")[0].ref == b
        assert index.search([1.0, 0.0], "m3@1") == ()
        with pytest.raises(ValueError):
            index.search([1.0, 0.0, 0.0], "m1@1")
        with pytest.raises(ValueError):
            index.upsert(ref("bad", model_key="m1@1", dimension=3), (1.0, 0.0, 0.0))
        with pytest.raises(ValueError):
            index.upsert(ref("bad2"), (1.0, 0.0, 0.0))
        with pytest.raises(ValueError):
            index.upsert(ref("zero"), (0.0, 0.0))
        # Другой архив — отдельная partition с собственной dimension.
        index.upsert(ref("a", archive_id="archive-a", dimension=3), (1.0, 0.0, 0.0))
        assert index.stats(archive_id="archive-a").dimensions == (3,)


def test_clear_scoped_and_global(tmp_path: Path) -> None:
    with SqliteVectorIndex(tmp_path / "vectors.sqlite") as index:
        legacy = ref("same")
        other = ref("same", archive_id="archive-a")
        index.upsert(legacy, (1.0, 0.0))
        index.upsert(other, (1.0, 0.0))
        index.clear()
        assert index.list_refs(archive_id=None) == (other,)
        index.clear(archive_id="archive-a")
        assert index.list_refs(archive_id=None) == ()
        index.upsert(legacy, (1.0, 0.0))
        index.upsert(other, (1.0, 0.0))
        index.clear(archive_id=None)
        assert len(index) == 0


def test_rebuild_validates_and_replaces_transactionally(tmp_path: Path) -> None:
    path = tmp_path / "vectors.sqlite"
    with SqliteVectorIndex(path) as index:
        old = ref("old")
        index.upsert(old, (1.0, 0.0))

        good = ref("good")
        with pytest.raises(ValueError):
            index.rebuild([(good, (1.0, 0.0)), (ref("bad", dimension=3), (1.0, 0.0))])
        assert index.list_refs() == (old,)

        with pytest.raises(ValueError):
            index.rebuild([good], vectors={})
        assert index.list_refs() == (old,)

        index.rebuild([good], vectors={good.content_hash: (0.0, 1.0)})
        assert index.list_refs() == (good,)
        assert index.search([0.0, 1.0], "clip@1")[0].ref == good

        index.rebuild({old: (0.0, 1.0)})
        assert index.list_refs() == (old,)
        assert index.search([0.0, 1.0], "clip@1")[0].ref == old

    with SqliteVectorIndex(path) as reopened:
        assert reopened.list_refs() == (old,)


def test_rejections_and_deterministic_tie_break(tmp_path: Path) -> None:
    with SqliteVectorIndex(tmp_path / "vectors.sqlite") as index:
        b = ref("tie-b")
        a = ref("tie-a")
        index.upsert(b, (0.0, 2.0))
        index.upsert(a, (0.0, 2.0))
        hits = index.search([0.0, 1.0], "clip@1", k=2)
        assert [hit.ref.content_hash for hit in hits] == sorted([a.content_hash, b.content_hash])
        for bad_vector in ([0.0, 0.0], [1.0, float("nan")], []):
            with pytest.raises(ValueError):
                index.search(bad_vector, "clip@1")
        with pytest.raises(ValueError):
            index.search([1.0, 0.0], "clip@1", k=0)
        with pytest.raises(ValueError):
            index.search([1.0, 0.0], "clip@1", min_score=float("nan"))
        with pytest.raises(ValueError):
            index.search([1.0, 0.0], "bad key")
        with pytest.raises(TypeError):
            index.search([1.0, 0.0], "clip@1", filters=1)  # type: ignore[arg-type]


def test_corrupt_rows_fail_closed(tmp_path: Path) -> None:
    path = tmp_path / "vectors.sqlite"
    with SqliteVectorIndex(path) as index:
        a = ref("a")
        index.upsert(a, (1.0, 0.0))

        raw = index._conn.execute(
            "SELECT vector FROM entries WHERE content_hash = ?", (a.content_hash,)
        ).fetchone()
        assert raw is not None
        corrupt = sqlite3.connect(path)
        with corrupt:
            corrupt.execute(
                "UPDATE entries SET vector = ? WHERE content_hash = ?",
                (b"bad", a.content_hash),
            )
        corrupt.close()
        with pytest.raises(ValueError):
            index.search([1.0, 0.0], "clip@1")
        with pytest.raises(ValueError):
            index.list_refs()
        with pytest.raises(ValueError):
            index.stats()

        metadata = sqlite3.connect(path)
        with metadata:
            metadata.execute(
                "UPDATE entries SET dtype = ? WHERE content_hash = ?",
                ("invalid-dtype", a.content_hash),
            )
        metadata.close()
        with pytest.raises(ValueError):
            index.list_refs()


def test_object_binding_persists_reopen_and_filters(tmp_path: Path) -> None:
    path = tmp_path / "object.sqlite"
    bound = ref("bound", object_id="e-1", object_kind="document")
    unbound = ref("unbound")
    with SqliteVectorIndex(path) as index:
        index.upsert(bound, (1.0, 0.0))
        index.upsert(unbound, (0.8, 0.6))
        hits = index.search(
            [1.0, 0.0], "clip@1", filters=lambda item: item.object_kind == "document"
        )
        assert len(hits) == 1
        assert hits[0].object_id == "e-1"
        assert hits[0].ref.object_kind == "document"

    with SqliteVectorIndex(path) as reopened:
        hits = reopened.search([1.0, 0.0], "clip@1")
        assert [(hit.object_id, hit.object_kind) for hit in hits] == [
            ("e-1", "document"),
            (None, None),
        ]
        refs = {item.content_hash: item for item in reopened.list_refs()}
        assert refs[bound.content_hash] == bound
        assert refs[unbound.content_hash] == unbound
        filtered = reopened.search(
            [1.0, 0.0], "clip@1", filters=lambda item: item.object_id == "e-1"
        )
        assert [hit.ref for hit in filtered] == [bound]


def test_old_entries_table_migrates_object_columns(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE entries ("
        "archive_id TEXT NOT NULL, model_key TEXT NOT NULL, content_hash TEXT NOT NULL, "
        "source_hash TEXT NOT NULL, dimension INTEGER NOT NULL, dtype TEXT NOT NULL, "
        "normalized INTEGER NOT NULL, producer TEXT NOT NULL, created_at TEXT NOT NULL, "
        "vector BLOB NOT NULL, PRIMARY KEY (archive_id, model_key, content_hash))"
    )
    conn.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "legacy",
            "clip@1",
            hashlib.sha256(b"old").hexdigest(),
            hashlib.sha256(b"src-old").hexdigest(),
            2,
            "float32",
            0,
            "test",
            NOW.isoformat(),
            __import__("struct").pack("<2f", 1.0, 0.0),
        ),
    )
    conn.commit()
    conn.close()

    with SqliteVectorIndex(path) as index:
        refs = index.list_refs()
        assert len(refs) == 1
        assert refs[0].object_id is None
        assert refs[0].object_kind is None
        assert index.search([1.0, 0.0], "clip@1")[0].ref == refs[0]
