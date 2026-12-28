"""tau/delta: cross-archive ReferenceValue/reverse index в storage."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hellen_axis.psi.contracts.alpha import (
    Actor,
    AxisDefinition,
    AxisKind,
    Entity,
    EntityId,
    ErrorCode,
    Kind,
    Provenance,
    Query,
    RefArchiveScope,
    RefClass,
    ReferenceLink,
    ReferenceValue,
    StorageSchema,
)

from hellen_storage.psi.contracts.delta import StorageResolver
from hellen_storage.psi.contracts.iota import facet_from_data, facet_to_data

NOW = datetime(2026, 1, 1, tzinfo=UTC)
PROVENANCE = Provenance(actor=Actor.USER, source="test", at=NOW)


def schema() -> StorageSchema:
    return StorageSchema(
        axes=(
            AxisDefinition(name="same_ref", kind=AxisKind.REFERENCE, target=Kind("note")),
            AxisDefinition(
                name="any_ref",
                kind=AxisKind.REFERENCE,
                target=Kind("note"),
                ref_archive_scope=RefArchiveScope.ANY,
            ),
            AxisDefinition(
                name="any_soft",
                kind=AxisKind.REFERENCE,
                target=Kind("note"),
                ref_class=RefClass.SOFT,
                ref_archive_scope=RefArchiveScope.ANY,
            ),
            AxisDefinition(
                name="any_edit",
                kind=AxisKind.REFERENCE,
                target=Kind("edit"),
                ref_archive_scope=RefArchiveScope.ANY,
            ),
        )
    )


def entity(
    entity_id: str,
    archive_id: str = "legacy",
    *,
    kind: str = "edit",
    facets: dict[str, object] | None = None,
) -> Entity:
    return Entity(
        id=EntityId(entity_id),
        kind=Kind(kind),
        archive_id=archive_id,
        provenance=PROVENANCE,
        facets=facets or {},  # type: ignore[arg-type]
    )


def make_store(kind: str, tmp_path: Path) -> Any:
    resolver = StorageResolver()
    if kind == "memory":
        return resolver.make_memory_storage(schema())
    if kind == "json":
        return resolver.make_json_storage(tmp_path / "json", schema())
    return resolver.make_sqlite_storage(tmp_path / "sqlite.db", schema())


@pytest.fixture(params=["memory", "json", "sqlite"])
def kind(request: pytest.FixtureRequest) -> str:
    return str(request.param)


async def test_cross_archive_reference_any_same_and_reverse_index(
    kind: str, tmp_path: Path
) -> None:
    storage = make_store(kind, tmp_path)
    try:
        assert await storage.upsert(entity("target", "archive-b", kind="note")) == []
        source = entity(
            "source",
            "archive-a",
            facets={
                "any_ref": (ReferenceValue(target=EntityId("target"), archive_id="archive-b"),)
            },
        )
        assert await storage.upsert(source) == []

        # get/query не смешивают архивы.
        assert await storage.get(EntityId("target")) is None
        assert (await storage.get(EntityId("target"), archive_id="archive-b")) is not None
        assert (await storage.query(Query())).ids == ()
        assert (await storage.query(Query(archive_id="archive-b"))).ids == (EntityId("target"),)
        assert (await storage.query(Query(archive_id="archive-a"))).ids == (EntityId("source"),)

        links = await storage.references_to(EntityId("target"), archive_id="archive-b")
        assert links == (
            ReferenceLink(axis="any_ref", entity_id=EntityId("source"), archive_id="archive-a"),
        )
        assert links[0].source_archive_id == "archive-a"
        assert await storage.references_to(EntityId("target")) == ()
        assert await storage.references_to(EntityId("target"), archive_id="archive-a") == ()

        # SAME запрещает explicit другой архив.
        rejected = entity(
            "same-source",
            "archive-a",
            facets={
                "same_ref": (ReferenceValue(target=EntityId("target"), archive_id="archive-b"),)
            },
        )
        errors = await storage.upsert(rejected)
        assert [error.code for error in errors] == [ErrorCode.REFERENCE_SCOPE_VIOLATION]
        assert await storage.get(EntityId("same-source"), archive_id="archive-a") is None

        if kind == "json":
            json_reopened: Any = StorageResolver().make_json_storage(tmp_path / "json")
            assert (
                await json_reopened.references_to(EntityId("target"), archive_id="archive-b")
                == links
            )
        if kind == "sqlite":
            storage.close()
            sqlite_reopened: Any = StorageResolver().make_sqlite_storage(tmp_path / "sqlite.db")
            assert (
                await sqlite_reopened.references_to(EntityId("target"), archive_id="archive-b")
                == links
            )
            sqlite_reopened.close()
    finally:
        if kind == "sqlite":
            storage.close()


async def test_cross_archive_hard_soft_missing_and_kind(kind: str, tmp_path: Path) -> None:
    storage = make_store(kind, tmp_path)
    try:
        missing_hard = entity(
            "source",
            "archive-a",
            facets={
                "any_ref": (ReferenceValue(target=EntityId("missing"), archive_id="archive-b"),)
            },
        )
        errors = await storage.upsert(missing_hard)
        assert [error.code for error in errors] == [ErrorCode.DANGLING_REFERENCE]

        missing_soft = entity(
            "soft-source",
            "archive-a",
            facets={
                "any_soft": (ReferenceValue(target=EntityId("missing"), archive_id="archive-b"),)
            },
        )
        assert await storage.upsert(missing_soft) == []

        assert await storage.upsert(entity("wrong", "archive-b", kind="note")) == []
        wrong_kind = entity(
            "kind-source",
            "archive-a",
            facets={
                "any_edit": (ReferenceValue(target=EntityId("wrong"), archive_id="archive-b"),)
            },
        )
        errors = await storage.upsert(wrong_kind)
        assert [error.code for error in errors] == [ErrorCode.REFERENCE_KIND_MISMATCH]
    finally:
        if kind == "sqlite":
            storage.close()


async def test_same_archive_legacy_reference_unchanged(kind: str, tmp_path: Path) -> None:
    storage = make_store(kind, tmp_path)
    try:
        assert await storage.upsert(entity("target", "legacy", kind="note")) == []
        source = entity(
            "source",
            "legacy",
            facets={"any_ref": (ReferenceValue(target=EntityId("target")),)},
        )
        assert await storage.upsert(source) == []
        links = await storage.references_to(EntityId("target"))
        assert links == (
            ReferenceLink(axis="any_ref", entity_id=EntityId("source"), archive_id="legacy"),
        )
        assert await storage.references_to(EntityId("target"), archive_id="archive-a") == ()
    finally:
        if kind == "sqlite":
            storage.close()


def test_reference_value_archive_id_codec_roundtrip_and_legacy() -> None:
    value = ReferenceValue(target=EntityId("t-1"), archive_id="archive-b")
    payload = facet_to_data(value)
    assert payload["archive_id"] == "archive-b"
    assert facet_from_data(payload) == value
    legacy = facet_from_data({"kind": "reference", "target": "t-1"})
    assert legacy == ReferenceValue(target=EntityId("t-1"))
