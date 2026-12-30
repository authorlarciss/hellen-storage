"""tau/beta: SqliteFtsIndex + TextSearchIndexBuilder text search slice."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hellen_axis.psi.contracts.alpha import (
    Actor,
    AxisDefinition,
    AxisKind,
    CategoricalValue,
    Entity,
    EntityId,
    Kind,
    Provenance,
    StorageSchema,
    TextValue,
)

from hellen_storage.alpha.public.text_search import (
    TextSearchMode,
    TextSearchQuery,
)
from hellen_storage.beta.public.sqlite_fts_index import SqliteFtsIndex
from hellen_storage.beta.public.text_search_index import TextSearchIndexBuilder
from hellen_storage.psi.contracts.beta import SqliteFtsIndex as ContractFtsIndex
from hellen_storage.psi.contracts.beta import TextSearchIndexBuilder as ContractBuilder
from hellen_storage.psi.contracts.delta import StorageResolver

NOW = datetime(2026, 1, 1, tzinfo=UTC)
PROVENANCE = Provenance(actor=Actor.USER, source="test", at=NOW)


def doc(
    entity_id: str,
    *,
    archive_id: str = "legacy",
    title: str | None = None,
    body: str | None = None,
    hidden: str | None = None,
    tag: str | None = None,
) -> Entity:
    facets: dict[str, tuple[object, ...]] = {}
    if title is not None:
        facets["title"] = (TextValue(title),)
    if body is not None:
        facets["body"] = (TextValue(body),)
    if hidden is not None:
        facets["hidden"] = (TextValue(hidden),)
    if tag is not None:
        facets["tag"] = (CategoricalValue(tag),)
    return Entity(
        id=EntityId(entity_id),
        kind=Kind("doc"),
        archive_id=archive_id,
        provenance=PROVENANCE,
        facets=facets,  # type: ignore[arg-type]
    )


def test_exports_and_context_reopen(tmp_path: Path) -> None:
    assert ContractFtsIndex is SqliteFtsIndex
    assert ContractBuilder is TextSearchIndexBuilder
    path = tmp_path / "fts" / "index.sqlite"
    with SqliteFtsIndex(path) as index:
        index.upsert(doc("e1", body="Hello, world! Привет мир."))
        assert index.stats().count == 1
    with SqliteFtsIndex(path) as reopened:
        hits = reopened.search(TextSearchQuery(query="привет"))
        assert [hit.entity_id for hit in hits] == [EntityId("e1")]
        assert reopened.search("hello")[0].entity_id == EntityId("e1")
        assert reopened.list()[0].text == "Hello, world! Привет мир."
        assert reopened.stats().entities == 1


def test_bm25_ranking_tie_break_punctuation_and_snippet(tmp_path: Path) -> None:
    with SqliteFtsIndex(tmp_path / "fts.sqlite") as index:
        index.upsert(doc("e-b", title="hello world"))
        index.upsert(doc("e-a", title="hello world"))
        index.upsert(doc("e-strong", title="hello hello hello other words here"))

        hits = index.search(TextSearchQuery(query="hello"))
        # Deterministic tie for equal BM25: entity_id ascending.
        assert [hit.entity_id for hit in hits] == [
            EntityId("e-strong"),
            EntityId("e-a"),
            EntityId("e-b"),
        ]
        assert hits[0].score >= hits[1].score
        assert hits[1].score == pytest.approx(hits[2].score)

        punct = index.search(TextSearchQuery(query="Hello, world!"))
        assert [hit.entity_id for hit in punct] == [EntityId("e-a"), EntityId("e-b")]
        snippet = index.search(TextSearchQuery(query="hello", snippet=True))[0]
        assert snippet.snippet is not None
        assert "<mark>" in snippet.snippet


def test_archive_scope_axes_filters_limit_clear_delete_rebuild(tmp_path: Path) -> None:
    with SqliteFtsIndex(tmp_path / "fts.sqlite") as index:
        index.upsert(doc("same", title="legacy hello", body="common body"))
        index.upsert(doc("other", archive_id="archive-a", title="other hello"))
        index.upsert(
            doc(
                "same",
                archive_id="archive-a",
                title="a hello",
                tag="news",
            )
        )

        assert [hit.entity_id for hit in index.search(TextSearchQuery(query="hello"))] == [
            EntityId("same")
        ]
        assert index.search(TextSearchQuery(query="hello", archive_id=None))[0].archive_id in {
            "archive-a",
            "legacy",
        }
        assert len(index.search(TextSearchQuery(query="hello", archive_id=None))) == 3
        assert [
            hit.archive_id for hit in index.search(TextSearchQuery(query="hello", archive_id=None))
        ].count("archive-a") == 2
        # axes filter
        only_title = index.search(TextSearchQuery(query="common", axes=("title",)))
        assert only_title == ()
        only_body = index.search(TextSearchQuery(query="common", axes=("body",)))
        assert [hit.entity_id for hit in only_body] == [EntityId("same")]
        # limit
        assert len(index.search(TextSearchQuery(query="hello", archive_id=None, limit=1))) == 1
        # empty query/unknown term
        assert index.search("") == ()
        assert index.search("   ") == ()
        assert index.search(TextSearchQuery(query="", archive_id=None)) == ()
        assert index.search("no-such-token") == ()
        # stats
        stats = index.stats(archive_id=None)
        assert stats.count == 5
        assert stats.entities == 3
        assert stats.archives == ("archive-a", "legacy")
        assert stats.axes == ("body", "tag", "title")

        # upsert replaces entity entries
        index.upsert(doc("same", title="changed entirely"))
        assert index.search("hello", archive_id="legacy") == ()
        assert any(hit.entity_id == EntityId("same") for hit in index.search("changed"))

        # delete by entity / id+archive
        assert index.delete(doc("same", archive_id="archive-a")) is True
        assert index.delete(EntityId("same"), archive_id="legacy") is True
        assert index.delete("same") is False
        assert index.stats(archive_id=None).count == 1

        # clear scoped then all
        index.clear(archive_id="archive-a")
        assert index.stats(archive_id=None).count == 0
        index.upsert(doc("l", title="keep legacy"))
        index.upsert(doc("a", archive_id="archive-a", title="drop archive"))
        index.clear(archive_id="archive-a")
        assert index.stats(archive_id=None).count == 1
        assert index.search("drop", archive_id=None) == ()
        index.clear()
        assert index.stats(archive_id=None).count == 0
        index.upsert(doc("l", title="keep legacy"))
        index.upsert(doc("a", archive_id="archive-a", title="drop archive"))
        index.clear(archive_id=None)
        assert index.stats(archive_id=None).count == 0

        # rebuild
        index.rebuild(
            [doc("r1", title="rebuild one"), doc("r2", title="rebuild two")], axes=("title",)
        )
        assert [hit.entity_id for hit in index.search("rebuild")] == [
            EntityId("r1"),
            EntityId("r2"),
        ]
        with pytest.raises(TypeError):
            index.rebuild([doc("x"), "bad"])  # type: ignore[list-item]


def test_cyrillic_unicode_trigram_substring_and_snippet(tmp_path: Path) -> None:
    with SqliteFtsIndex(tmp_path / "fts.sqlite") as index:
        index.upsert(doc("ru", title="Привет, мир! Это подстрока для триграмм."))
        index.upsert(doc("en", title="prefix_substring_suffix"))
        assert [hit.entity_id for hit in index.search("привет")] == [EntityId("ru")]
        assert [hit.entity_id for hit in index.search("Привет, мир!")] == [EntityId("ru")]
        trigram = index.search(TextSearchQuery(query="ривет", mode=TextSearchMode.TRIGRAM))
        assert [hit.entity_id for hit in trigram] == [EntityId("ru")]
        sub = index.search(TextSearchQuery(query="substr", mode="trigram"))
        assert [hit.entity_id for hit in sub] == [EntityId("en")]
        assert index.search("sub", mode="trigram")[0].entity_id == EntityId("en")
        punct = index.search(TextSearchQuery(query="подстрока", mode="trigram", snippet=True))
        assert punct[0].snippet is not None


def test_missing_and_wrong_tables_recover_on_reopen(tmp_path: Path) -> None:
    path = tmp_path / "fts.sqlite"
    with SqliteFtsIndex(path) as index:
        index.upsert(doc("e1", title="hello"))
        index._conn.execute("DROP TABLE entries")
        index._conn.execute("DROP TABLE entries_trigram")
        index._conn.commit()
    with SqliteFtsIndex(path) as reopened:
        assert reopened.stats().count == 0
        reopened.upsert(doc("e2", title="recovered"))
        assert [hit.entity_id for hit in reopened.search("recovered")] == [EntityId("e2")]

    wrong_path = tmp_path / "wrong.sqlite"
    conn = sqlite3.connect(wrong_path)
    conn.execute("CREATE TABLE entries (x TEXT)")
    conn.commit()
    conn.close()
    with SqliteFtsIndex(wrong_path) as migrated:
        migrated.upsert(doc("e3", title="migrated"))
        assert [hit.entity_id for hit in migrated.search("migrated")] == [EntityId("e3")]


@pytest.fixture(params=["memory", "json", "sqlite"])
def source_storage(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    schema = StorageSchema(
        axes=(
            AxisDefinition(name="title", kind=AxisKind.TEXT, searchable=True),
            AxisDefinition(name="body", kind=AxisKind.TEXT, searchable=True),
            AxisDefinition(name="hidden", kind=AxisKind.TEXT, searchable=False),
            AxisDefinition(name="tag", kind=AxisKind.CATEGORICAL, searchable=True),
        )
    )
    resolver = StorageResolver()
    if request.param == "memory":
        return resolver.make_memory_storage(schema)
    if request.param == "json":
        return resolver.make_json_storage(tmp_path / "json", schema)
    return resolver.make_sqlite_storage(tmp_path / "sqlite.db", schema)


async def test_builder_from_memory_json_sqlite_searchable_axes_and_scope(
    source_storage: Any, tmp_path: Path
) -> None:
    await source_storage.upsert(
        doc(
            "legacy-doc",
            title="legacy search",
            body="secret body",
            hidden="hiddenword",
            tag="alpha",
        )
    )
    await source_storage.upsert(
        doc("other-doc", archive_id="archive-a", title="archived search", hidden="hiddenword")
    )

    index_path = tmp_path / f"built-{id(source_storage)}.sqlite"
    builder = TextSearchIndexBuilder(source_storage)
    index = await builder.build(index_path)
    try:
        assert isinstance(index, SqliteFtsIndex)
        assert [hit.entity_id for hit in index.search("legacy search")] == [EntityId("legacy-doc")]
        assert index.search("hiddenword") == ()  # searchable=False ось не индексируется
        assert index.search(TextSearchQuery(query="secret", axes=("body",)))[
            0
        ].entity_id == EntityId("legacy-doc")
        assert index.search("archived") == ()  # default legacy scope
        assert index.stats(archive_id=None).archives == ("legacy",)
        assert index.stats().axes == ("body", "tag", "title")
    finally:
        index.close()

    reopened = SqliteFtsIndex(index_path)
    try:
        assert reopened.search("legacy")[0].entity_id == EntityId("legacy-doc")
    finally:
        reopened.close()

    all_index = await TextSearchIndexBuilder(source_storage, archive_id=None).build(
        tmp_path / "all.sqlite"
    )
    try:
        assert reopened_archive_ids(all_index) == ("archive-a", "legacy")
        archived = all_index.search(TextSearchQuery(query="archived", archive_id=None))
        assert [hit.entity_id for hit in archived] == [EntityId("other-doc")]
        assert all_index.search("hiddenword") == ()
    finally:
        all_index.close()


def reopened_archive_ids(index: SqliteFtsIndex) -> tuple[str, ...]:
    return index.stats(archive_id=None).archives


async def test_text_builder_excludes_tombstones(source_storage: Any, tmp_path: Path) -> None:
    await source_storage.upsert(doc("live-text", title="visible fresh"))
    tomb = replace(doc("dead-text", title="visible dead"), deleted_at=NOW)
    assert await source_storage.upsert(tomb) == []
    index = await TextSearchIndexBuilder(source_storage).build(tmp_path / "tomb.sqlite")
    try:
        assert [hit.entity_id for hit in index.search("visible")] == [EntityId("live-text")]
        assert all(hit.entity_id != EntityId("dead-text") for hit in index.list())
    finally:
        index.close()
