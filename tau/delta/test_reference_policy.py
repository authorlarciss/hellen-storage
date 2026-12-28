"""tau/delta: reference policy metadata в storage codec/validation."""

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
    OnDelete,
    Provenance,
    RefArchiveScope,
    RefClass,
    ReferenceValue,
    StorageSchema,
)

from hellen_storage.psi.contracts.delta import StorageResolver
from hellen_storage.psi.contracts.iota import schema_from_data, schema_to_data

NOW = datetime(2026, 1, 1, tzinfo=UTC)
PROVENANCE = Provenance(actor=Actor.USER, source="test", at=NOW)


def reference_schema(**kwargs: object) -> StorageSchema:
    return StorageSchema(
        axes=(
            AxisDefinition(
                name="ref",
                kind=AxisKind.REFERENCE,
                target=Kind("edit"),
                **kwargs,  # type: ignore[arg-type]
            ),
        )
    )


def entity(**facets: object) -> Entity:
    return Entity(
        id=EntityId("e-1"),
        kind=Kind("edit"),
        provenance=PROVENANCE,
        facets=facets,  # type: ignore[arg-type]
    )


def test_storage_codec_reference_policy_roundtrip_and_legacy_defaults() -> None:
    schema = reference_schema(
        ref_class=RefClass.SOFT,
        ref_archive_scope=RefArchiveScope.ANY,
        on_delete=OnDelete.SET_NULL,
    )
    restored = schema_from_data(schema_to_data(schema))
    axis = restored.axis("ref")
    assert axis is not None
    assert axis.ref_class is RefClass.SOFT
    assert axis.ref_archive_scope is RefArchiveScope.ANY
    assert axis.on_delete is OnDelete.SET_NULL

    legacy = schema_from_data(
        {
            "version": 1,
            "axes": [
                {
                    "name": "ref",
                    "kind": "reference",
                    "multi": False,
                    "target": "edit",
                    "strict": False,
                    "values": [],
                    "sortable": False,
                    "searchable": False,
                    "description": None,
                }
            ],
        }
    )
    legacy_axis = legacy.axis("ref")
    assert legacy_axis is not None
    assert legacy_axis.ref_class is RefClass.HARD
    assert legacy_axis.ref_archive_scope is RefArchiveScope.SAME
    assert legacy_axis.on_delete is OnDelete.RESTRICT


async def test_soft_and_hard_reference_validation() -> None:
    soft = StorageResolver().make_memory_storage(reference_schema(ref_class=RefClass.SOFT))
    errors = await soft.upsert(entity(ref=(ReferenceValue(target=EntityId("missing")),)))
    assert errors == []
    wrong = Entity(
        id=EntityId("wrong"),
        kind=Kind("note"),
        provenance=PROVENANCE,
    )
    assert await soft.upsert(wrong) == []
    errors = await soft.upsert(
        Entity(
            id=EntityId("e-2"),
            kind=Kind("edit"),
            provenance=PROVENANCE,
            facets={"ref": (ReferenceValue(target=EntityId("wrong")),)},
        )
    )
    assert [error.code for error in errors] == [ErrorCode.REFERENCE_KIND_MISMATCH]

    hard = StorageResolver().make_memory_storage(reference_schema())
    errors = await hard.upsert(entity(ref=(ReferenceValue(target=EntityId("missing")),)))
    assert [error.code for error in errors] == [ErrorCode.DANGLING_REFERENCE]


@pytest.mark.parametrize("kind", ["json", "sqlite"])
async def test_schema_persists_reference_policy(kind: str, tmp_path: Path) -> None:
    schema = reference_schema(
        ref_class=RefClass.SOFT,
        ref_archive_scope=RefArchiveScope.SAME,
        on_delete=OnDelete.RETAIN,
    )
    resolver = StorageResolver()
    if kind == "json":
        first: Any = resolver.make_json_storage(tmp_path / "json", schema)
        second = resolver.make_json_storage(tmp_path / "json")
    else:
        first = resolver.make_sqlite_storage(tmp_path / "sqlite.db", schema)
        first.close()
        second = resolver.make_sqlite_storage(tmp_path / "sqlite.db")
    try:
        axis = (await second.get_schema()).axis("ref")
        assert axis is not None
        assert axis.ref_class is RefClass.SOFT
        assert axis.on_delete is OnDelete.RETAIN
    finally:
        if hasattr(second, "close"):
            second.close()
