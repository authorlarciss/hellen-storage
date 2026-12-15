"""tau/mu: версия пакета читается из контракта и с корня пакета."""

from __future__ import annotations

import hellen_storage
from hellen_storage.psi.contracts.mu import __version__


def test_version() -> None:
    assert __version__


def test_package_root_exports_version() -> None:
    assert hellen_storage.__version__ == __version__
