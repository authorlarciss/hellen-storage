"""Логика модуля: чистые функции без ввода-вывода."""

from __future__ import annotations

from hellen_storage.psi.contracts.alpha import Identity


def describe(identity: Identity) -> str:
    """Короткое описание объекта: домен и вид через двоеточие."""
    return f"{identity.domain}:{identity.kind}"
