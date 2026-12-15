"""Сборка приложения: единственное место, где модули соединяются."""

from __future__ import annotations

from hellen_storage.psi.application import Application
from hellen_storage.psi.context import Context
from hellen_storage.psi.contracts.sigma import LoggingConfig, setup_logging


def build_application(level: str = "INFO") -> Application:
    """Собрать приложение: контекст и журналирование."""
    context = Context()
    setup_logging(LoggingConfig(level=level))
    return Application(context)


__all__ = ["build_application"]
