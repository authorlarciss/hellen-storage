"""tau/alpha: storage port объявлен и не привязан к backend."""

from __future__ import annotations

import pytest

from hellen_storage.psi.contracts.alpha import (
    IEntitySource,
    IReferenceIndex,
    ISimilarityIndex,
    IStorageEngine,
)


def test_storage_port_is_abstract() -> None:
    with pytest.raises(TypeError):
        IStorageEngine()  # type: ignore[abstract]
    assert issubclass(IStorageEngine, object)


def test_optional_ports_are_declared() -> None:
    assert IReferenceIndex.__abstractmethods__
    assert ISimilarityIndex.__abstractmethods__
    assert IEntitySource.__abstractmethods__
