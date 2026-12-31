"""tau/beta: optional HnswVectorIndex with fake hnswlib injection + real skip."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from hellen_storage.psi.contracts.alpha import (
    EmbeddingRef,
    IVectorIndex,
    VectorIndexStats,
)
from hellen_storage.psi.contracts.beta import (
    ExactVectorIndex,
    HnswUnavailableError,
    HnswVectorIndex,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def ref(
    name: str,
    *,
    archive_id: str = "legacy",
    provider_id: str | None = None,
    model_key: str = "clip@1",
    dimension: int = 2,
    object_id: str | None = None,
    object_kind: str | None = None,
) -> EmbeddingRef:
    return EmbeddingRef(
        content_hash=hashlib.sha256(name.encode()).hexdigest(),
        model_key=model_key,
        dimension=dimension,
        dtype="float32",
        normalized=False,
        source_hash=hashlib.sha256(f"src:{name}".encode()).hexdigest(),
        producer="test",
        created_at=NOW,
        archive_id=archive_id,
        provider_id=provider_id,
        object_id=object_id,
        object_kind=object_kind,
    )


def _cosine_distance(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    ln = math.sqrt(sum(a * a for a in left))
    rn = math.sqrt(sum(b * b for b in right))
    if ln == 0.0 or rn == 0.0:
        return 1.0
    return 1.0 - max(-1.0, min(1.0, dot / (ln * rn)))


class FakeIndex:
    def __init__(self, space: str, dim: int) -> None:
        self.space = space
        self.dim = dim
        self.items: dict[int, list[float]] = {}
        self.deleted: set[int] = set()
        self.max_elements = 0
        self.ef = 0

    def init_index(
        self,
        *,
        max_elements: int,
        ef_construction: int = 200,
        M: int = 16,  # noqa: N803
        random_seed: int = 100,
    ) -> None:
        del ef_construction, M, random_seed
        self.max_elements = max_elements

    def resize_index(self, new_size: int) -> None:
        self.max_elements = new_size

    def add_items(self, vectors: list[list[float]], ids: list[int]) -> None:
        for vector, label in zip(vectors, ids, strict=True):
            self.items[int(label)] = [float(value) for value in vector]
            self.deleted.discard(int(label))
            self.max_elements = max(self.max_elements, int(label) + 1)

    def mark_deleted(self, label: int) -> None:
        self.deleted.add(int(label))

    def set_ef(self, value: int) -> None:
        self.ef = value

    def get_current_count(self) -> int:
        return len(set(self.items) - self.deleted)

    def knn_query(
        self, vectors: list[list[float]], k: int
    ) -> tuple[list[list[int]], list[list[float]]]:
        query = [float(value) for value in vectors[0]]
        candidates = [
            (label, _cosine_distance(query, vector))
            for label, vector in self.items.items()
            if label not in self.deleted
        ]
        candidates.sort(key=lambda item: (item[1], item[0]))
        selected = candidates[: max(1, min(k, len(candidates)))]
        return (
            [[label for label, _ in selected]],
            [[distance for _, distance in selected]],
        )

    def save_index(self, path: str) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "dim": self.dim,
                    "max_elements": self.max_elements,
                    "items": self.items,
                    "deleted": sorted(self.deleted),
                }
            ),
            encoding="utf-8",
        )

    def load_index(self, path: str, max_elements: int = 0) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.items = {int(key): value for key, value in payload["items"].items()}
        self.deleted = {int(value) for value in payload["deleted"]}
        self.max_elements = max(int(payload["max_elements"]), max_elements)


class FakeHnswlib:
    load_calls: list[str] = []
    save_calls: list[str] = []

    class Index(FakeIndex):
        def save_index(self, path: str) -> None:
            FakeHnswlib.save_calls.append(path)
            super().save_index(path)

        def load_index(self, path: str, max_elements: int = 0) -> None:
            FakeHnswlib.load_calls.append(path)
            super().load_index(path, max_elements)


def fake_module() -> Any:
    FakeHnswlib.load_calls = []
    FakeHnswlib.save_calls = []
    return FakeHnswlib


def test_unavailable_hnswlib_fails_closed(tmp_path: Path) -> None:
    if HnswVectorIndex.is_available():
        pytest.skip("real hnswlib installed; unavailable branch not applicable")
    with pytest.raises(HnswUnavailableError):
        HnswVectorIndex(tmp_path / "hnsw")


def test_fake_injection_sys_modules_and_constructor(tmp_path: Path) -> None:
    module = fake_module()
    idx = HnswVectorIndex(tmp_path / "construct", hnswlib_module=module)
    protocol: IVectorIndex = idx
    assert isinstance(protocol, IVectorIndex)
    assert idx.list_refs() == ()
    idx.close()

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setitem(sys.modules, "hnswlib", module)
    try:
        injected = HnswVectorIndex(tmp_path / "sysmodule")
        assert injected.stats() == VectorIndexStats(count=0, models=0)
        injected.close()
    finally:
        monkeypatch.undo()


def test_exact_parity_small_across_archive_provider_model_and_binding(tmp_path: Path) -> None:
    exact = ExactVectorIndex()
    hnsw = HnswVectorIndex(
        tmp_path / "hnsw", hnswlib_module=fake_module(), exact_scan_threshold=256
    )
    entries = [
        (ref("a", provider_id="p1", object_id="e-a", object_kind="doc"), (1.0, 0.0)),
        (ref("b", provider_id="p1", object_id="e-b", object_kind="doc"), (0.6, 0.8)),
        (ref("c", provider_id="p2"), (0.0, 1.0)),
        (ref("same", provider_id="p1", archive_id="archive-a"), (1.0, 0.0)),
        (ref("m2", provider_id="p1", model_key="clip@2"), (0.8, 0.6)),
    ]
    for item, vector in entries:
        exact.upsert(item, vector)
        hnsw.upsert(item, vector)
    try:
        assert hnsw.stats() == exact.stats()
        assert hnsw.stats().providers == ("p1", "p2")
        assert hnsw.stats(archive_id=None).archives == ("archive-a", "legacy")
        assert hnsw.list_refs() == exact.list_refs()
        assert hnsw.list_refs(archive_id=None) == exact.list_refs(archive_id=None)
        assert hnsw.list_refs(provider_id="p1") == exact.list_refs(provider_id="p1")
        assert hnsw.search([1.0, 0.0], "clip@1") == exact.search([1.0, 0.0], "clip@1")
        assert hnsw.search([1.0, 0.0], "clip@1", provider_id="p1") == exact.search(
            [1.0, 0.0], "clip@1", provider_id="p1"
        )
        assert hnsw.search([1.0, 0.0], "clip@1", archive_id="archive-a") == exact.search(
            [1.0, 0.0], "clip@1", archive_id="archive-a"
        )
        assert hnsw.search(
            [1.0, 0.0], "clip@1", filters=lambda item: item.object_id == "e-a"
        ) == exact.search([1.0, 0.0], "clip@1", filters=lambda item: item.object_id == "e-a")
        assert hnsw.search([1.0, 0.0], "clip@1", min_score=0.5) == exact.search(
            [1.0, 0.0], "clip@1", min_score=0.5
        )
        hit = hnsw.search([1.0, 0.0], "clip@1", provider_id="p1")[0]
        assert hit.object_id == "e-a"
        assert hit.object_kind == "doc"
        assert hnsw.search([1.0, 0.0], "clip@1", provider_id="missing") == ()
    finally:
        hnsw.close()


def test_persistence_reopen_save_load_and_rebuild_from_metadata(tmp_path: Path) -> None:
    path = tmp_path / "persisted"
    module = fake_module()
    with HnswVectorIndex(path, hnswlib_module=module) as index:
        a = ref("a", provider_id="p1", object_id="oa", object_kind="doc")
        b = ref("b", provider_id="p2")
        index.upsert(a, (1.0, 0.0))
        index.upsert(b, (0.0, 1.0))
        assert (path / "metadata.sqlite").exists()
        assert len(list((path / "hnsw").glob("*.bin"))) == 2
        assert FakeHnswlib.save_calls

    # Reopen loads hnswlib save/load files; metadata survives.
    calls_before = len(FakeHnswlib.load_calls)
    reopened = HnswVectorIndex(path, hnswlib_module=module)
    try:
        assert len(FakeHnswlib.load_calls) >= calls_before + 2
        assert reopened.list_refs() == (
            tuple(sorted((a, b), key=lambda item: (item.archive_id, item.provider_id or "")))
        )
        hit = reopened.search([1.0, 0.0], "clip@1", provider_id="p1")[0]
        assert hit.object_id == "oa"
        assert hit.ref.provider_id == "p1"
        assert reopened.delete(a) is True
        assert reopened.stats().count == 1
    finally:
        reopened.close()

    # Missing hnsw file → rebuilds partition from canonical metadata.
    for file in (path / "hnsw").glob("*.bin"):
        file.unlink()
    rebuilt = HnswVectorIndex(path, hnswlib_module=fake_module())
    try:
        assert rebuilt.stats().count == 1
        assert rebuilt.list_refs()[0].content_hash == b.content_hash
        assert rebuilt.search([0.0, 1.0], "clip@1", provider_id="p2")[0].ref == b
    finally:
        rebuilt.close()


def test_partitions_dimension_provider_clear_delete_and_rebuild(tmp_path: Path) -> None:
    path = tmp_path / "multi"
    with HnswVectorIndex(path, hnswlib_module=fake_module()) as index:
        d2 = ref("d2", provider_id="p", dimension=2)
        d3 = ref("d3", provider_id="p", dimension=3)
        other = ref("other", provider_id="q", dimension=2)
        index.upsert(d2, (1.0, 0.0))
        index.upsert(d3, (0.0, 1.0, 0.0))
        index.upsert(other, (0.0, 1.0))
        assert index.stats().dimensions == (2, 3)
        assert index.search([1.0, 0.0], "clip@1")[0].ref == d2
        assert index.search([0.0, 1.0, 0.0], "clip@1")[0].ref == d3
        with pytest.raises(ValueError):
            index.search([1.0, 0.0, 0.0], "clip@1", provider_id="q")

        assert index.delete(d2) is True
        assert index.list_refs(provider_id="p") == (d3,)
        index.clear(provider_id="q")
        assert index.list_refs(provider_id="q") == ()
        assert index.stats().count == 1

        new_ref = ref("new", provider_id="p", dimension=2)
        index.rebuild([(new_ref, (1.0, 0.0))])
        assert index.list_refs() == (new_ref,)
        assert index.search([1.0, 0.0], "clip@1")[0].ref == new_ref


@pytest.mark.skipif(not HnswVectorIndex.is_available(), reason="hnswlib not installed")
def test_real_hnswlib_smoke(tmp_path: Path) -> None:
    path = tmp_path / "real"
    a = ref("real-a", provider_id="p1", object_id="oa", object_kind="doc")
    b = ref("real-b", provider_id="p1")
    with HnswVectorIndex(path) as index:
        index.upsert(a, (1.0, 0.0))
        index.upsert(b, (0.0, 1.0))
        hits = index.search([1.0, 0.0], "clip@1", provider_id="p1")
        assert [hit.ref for hit in hits] == [a, b]
        assert hits[0].object_id == "oa"
        assert index.delete(a) is True
        assert index.search([1.0, 0.0], "clip@1", provider_id="p1")[0].ref == b
        assert index.stats().count == 1

    with HnswVectorIndex(path) as reopened:
        refs = reopened.list_refs()
        assert len(refs) == 1 and refs[0].content_hash == b.content_hash
        assert reopened.search([0.0, 1.0], "clip@1", provider_id="p1")[0].ref == b
        assert reopened.search([1.0, 0.0], "clip@1", provider_id="p1")[0].ref == b
