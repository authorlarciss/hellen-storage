"""tau/alpha: публичный IVectorIndex port и generic VectorHit."""

from __future__ import annotations

import pytest

from hellen_storage.psi.contracts.alpha import (
    IVectorIndex,
    VectorHit,
    VectorIndexStats,
)


def test_vector_hit_is_generic_result() -> None:
    hit = VectorHit(ref="external-id", score=0.5)
    assert hit.ref == "external-id"
    assert hit.content_hash == "external-id"
    assert hit.id == "external-id"
    assert hit.score == 0.5
    with pytest.raises(ValueError):
        VectorHit(ref="x", score=float("nan"))
    with pytest.raises(ValueError):
        VectorHit(ref="x", score=2.0)


def test_vector_index_stats_aliases() -> None:
    stats = VectorIndexStats(
        count=2,
        models=1,
        model_keys=("clip@1",),
        dimensions=(2,),
    )
    assert stats.entries == 2
    assert stats.size == 2
    assert stats.model_count == 1


def test_ivectorindex_is_abstract() -> None:
    with pytest.raises(TypeError):
        IVectorIndex()  # type: ignore[abstract]
