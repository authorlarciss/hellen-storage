"""tau/alpha: EmbeddingRef metadata и helpers из Artifact/Derivation."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta, timezone

import pytest
from hellen_axis.psi.contracts.alpha import Artifact, ArtifactRef, Derivation, make_artifact

from hellen_storage.iota.public.embeddings import EMBEDDING_MEDIA_TYPE, encode_embedding
from hellen_storage.psi.contracts.alpha import (
    EmbeddingDType,
    EmbeddingRef,
    created_at_from_derivation,
    dimension_from_artifact,
    dimension_from_artifact_ref,
    model_key_from_derivation,
    source_hash_from_artifact,
    source_hash_of,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def derivation() -> Derivation:
    return Derivation(plugin="clip", version="1.2", at=NOW)


def artifact(values: tuple[float, ...] = (1.0, 2.0, 3.0)) -> Artifact:
    return make_artifact(encode_embedding(values), EMBEDDING_MEDIA_TYPE)


def embedding_ref(**overrides: object) -> EmbeddingRef:
    base: dict[str, object] = {
        "content_hash": sha(b"embedding"),
        "model_key": "clip@1.2",
        "dimension": 3,
        "dtype": "float32",
        "normalized": False,
        "source_hash": sha(b"source"),
        "producer": "clip",
        "created_at": NOW,
    }
    base.update(overrides)
    return EmbeddingRef(**base)  # type: ignore[arg-type]


def test_embedding_ref_valid_and_utc() -> None:
    plus_two = timezone(timedelta(hours=2))
    ref = embedding_ref(created_at=datetime(2026, 1, 1, 2, 0, tzinfo=plus_two))
    assert ref.content_hash == sha(b"embedding")
    assert ref.model_key == "clip@1.2"
    assert ref.dimension == 3
    assert ref.dtype is EmbeddingDType.FLOAT32
    assert str(ref.dtype) == "float32"
    assert ref.normalized is False
    assert ref.source_hash == sha(b"source")
    assert ref.producer == "clip"
    assert ref.created_at == NOW
    assert ref.archive_id == "legacy"
    assert ref.object_id is None
    assert ref.object_kind is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"content_hash": "not-sha"},
        {"content_hash": "A" * 64},
        {"model_key": ""},
        {"model_key": " "},
        {"model_key": "bad key"},
        {"dimension": 0},
        {"dimension": -1},
        {"dimension": True},
        {"dtype": "float64"},
        {"dtype": "int16"},
        {"normalized": "yes"},
        {"source_hash": ""},
        {"source_hash": "bad hash"},
        {"producer": ""},
        {"created_at": datetime(2026, 1, 1)},
        {"created_at": "2026-01-01T00:00:00Z"},
        {"archive_id": ""},
        {"archive_id": "bad id"},
        {"archive_id": "архив"},
        {"object_id": "e-1"},
        {"object_kind": "document"},
        {"object_id": "", "object_kind": "document"},
        {"object_id": "e-1", "object_kind": " "},
        {"provider_id": ""},
        {"provider_id": " provider "},
        {"provider_id": "provider a"},
    ],
)
def test_embedding_ref_rejects_invalid(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        embedding_ref(**kwargs)


def test_helpers_from_derivation_and_source() -> None:
    deriv = derivation()
    assert model_key_from_derivation(deriv) == "clip@1.2"
    assert model_key_from_derivation(None) is None
    assert created_at_from_derivation(deriv) == NOW
    assert created_at_from_derivation(None) is None
    source = b"source text"
    assert source_hash_of(source) == sha(source)
    source_artifact = make_artifact(source, "text/plain")
    assert source_hash_from_artifact(source_artifact) == sha(source)


def test_dimension_from_artifact_by_dtype() -> None:
    assert dimension_from_artifact(artifact((1, 2, 3))) == 3
    assert (
        dimension_from_artifact(
            Artifact(content_hash=sha(b"a" * 4), media_type="x/y", data=b"a" * 4), "float16"
        )
        == 2
    )
    assert (
        dimension_from_artifact(
            Artifact(content_hash=sha(b"a" * 3), media_type="x/y", data=b"a" * 3), "int8"
        )
        == 3
    )
    with pytest.raises(ValueError):
        dimension_from_artifact(artifact((1, 2, 3)), "sparse")
    with pytest.raises(ValueError):
        dimension_from_artifact(make_artifact(b"abc", "x/y"))
    with pytest.raises(ValueError):
        dimension_from_artifact(make_artifact(b"", "x/y"))


def test_embedding_ref_from_artifact() -> None:
    art = artifact((1.0, 2.0, 3.0))
    deriv = derivation()
    source = b"source text"
    ref = EmbeddingRef.from_artifact(
        art,
        deriv,
        source_hash=sha(source),
        normalized=True,
        archive_id="archive-a",
    )
    assert ref.content_hash == art.content_hash
    assert ref.model_key == "clip@1.2"
    assert ref.dimension == 3
    assert ref.dtype is EmbeddingDType.FLOAT32
    assert ref.normalized is True
    assert ref.source_hash == sha(source)
    assert ref.producer == "clip"
    assert ref.created_at == NOW
    assert ref.archive_id == "archive-a"
    assert ref.object_id is None
    assert ref.object_kind is None

    bound = EmbeddingRef.from_artifact(
        art,
        deriv,
        archive_id="archive-a",
        object_id="e-1",
        object_kind="document",
        provider_id="provider-a",
    )
    assert bound.object_id == "e-1"
    assert bound.object_kind == "document"
    assert bound.provider_id == "provider-a"

    via_source = EmbeddingRef.from_artifact(art, deriv, source=source)
    assert via_source.source_hash == sha(source)
    via_source_artifact = EmbeddingRef.from_artifact(
        art, deriv, source=make_artifact(source, "text/plain")
    )
    assert via_source_artifact.source_hash == sha(source)

    via_explicit = EmbeddingRef.from_artifact(
        art,
        model_key="manual@1",
        producer="manual",
        created_at=NOW,
        dtype="float32",
    )
    assert via_explicit.model_key == "manual@1"
    assert via_explicit.source_hash == art.content_hash


def test_embedding_ref_from_artifact_ref() -> None:
    art = artifact((1.0, 2.0, 3.0))
    deriv = derivation()
    artifact_ref = ArtifactRef(
        content_hash=art.content_hash,
        media_type=art.media_type,
        size=art.size,
        derived_by=deriv,
    )
    assert dimension_from_artifact_ref(artifact_ref) == 3
    ref = EmbeddingRef.from_artifact_ref(
        artifact_ref, source_hash=sha(b"source"), archive_id="archive-a"
    )
    assert ref.content_hash == art.content_hash
    assert ref.model_key == "clip@1.2"
    assert ref.dimension == 3
    assert ref.created_at == NOW
    assert ref.archive_id == "archive-a"
    assert ref.object_id is None
    assert ref.object_kind is None
    bound_ref = EmbeddingRef.from_artifact_ref(
        artifact_ref,
        archive_id="archive-a",
        object_id="e-1",
        object_kind="document",
        provider_id="provider-a",
    )
    assert bound_ref.object_id == "e-1"
    assert bound_ref.object_kind == "document"
    assert bound_ref.provider_id == "provider-a"
