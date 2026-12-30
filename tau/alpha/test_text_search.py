"""tau/alpha: TextSearch DTO/query/port validation."""

from __future__ import annotations

import pytest
from hellen_axis.psi.contracts.alpha import EntityId

from hellen_storage.psi.contracts.alpha import (
    DEFAULT_ARCHIVE_ID,
    ITextSearchIndex,
    TextSearchHit,
    TextSearchMode,
    TextSearchQuery,
    TextSearchStats,
)


def test_text_search_query_defaults_and_validation() -> None:
    query = TextSearchQuery(query="hello")
    assert query.archive_id == DEFAULT_ARCHIVE_ID
    assert query.limit == 50
    assert query.axes is None
    assert query.mode is TextSearchMode.UNICODE
    assert query.snippet is False

    trigram = TextSearchQuery(
        query="мир",
        archive_id=None,
        limit=5,
        axes=("title", "title", "body"),
        mode="trigram",
        snippet=True,
    )
    assert trigram.archive_id is None
    assert trigram.limit == 5
    assert trigram.axes == ("title", "body")
    assert trigram.mode is TextSearchMode.TRIGRAM
    assert trigram.snippet is True

    for kwargs in (
        {"limit": 0},
        {"limit": True},
        {"archive_id": "bad id"},
        {"axes": "title"},
        {"axes": ("",)},
        {"mode": "unknown"},
        {"snippet": "yes"},
    ):
        with pytest.raises((TypeError, ValueError)):
            TextSearchQuery(query="q", **kwargs)


def test_text_search_hit_and_stats() -> None:
    hit = TextSearchHit(
        entity_id=EntityId("e-1"),
        archive_id="archive-a",
        axis="title",
        text="Hello",
        score=0.5,
        snippet="<mark>Hello</mark>",
    )
    assert hit.entity_id == EntityId("e-1")
    assert hit.id == EntityId("e-1")
    assert hit.entity_key == ("archive-a", EntityId("e-1"))
    bounds = TextSearchHit(entity_id=EntityId("e-2"))
    assert bounds.archive_id == "legacy"
    assert bounds.axis == ""
    assert bounds.text == ""
    assert bounds.score == 0.0
    assert bounds.snippet is None

    with pytest.raises(ValueError):
        TextSearchHit(entity_id=EntityId("e"), archive_id="bad id")
    with pytest.raises(ValueError):
        TextSearchHit(entity_id=EntityId("e"), score=float("nan"))
    with pytest.raises(ValueError):
        TextSearchHit(entity_id=EntityId(""))

    stats = TextSearchStats(
        count=3,
        entities=2,
        archives=("archive-a", "legacy"),
        axes=("body", "title"),
    )
    assert stats.entries == 3
    assert stats.entity_count == 2
    assert stats.archive_count == 2
    assert stats.axis_count == 2
    assert stats["count"] == 3
    assert ITextSearchIndex.__abstractmethods__  # порт экспортирован
