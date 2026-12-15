"""tau/alpha: типы."""

from __future__ import annotations

from hellen_storage.psi.contracts.alpha import Identity


def test_identity() -> None:
    identity = Identity(domain="storage", kind="note")
    assert identity.kind == "note"
