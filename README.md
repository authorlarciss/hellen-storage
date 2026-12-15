# hellen-storage

Проект экосистемы Hellenic. Домен — `storage`, пакет — `hellen_storage`.

## Карта репозитория

| Каталог | Что там |
|---|---|
| `hellen_storage/` | модули проекта: `alpha`…`psi` |
| `tau/` | тесты, зеркалят модули |
| `lambda/` | документы и ADR |
| `eta/` | инструменты репозитория |
| `omega/` | релизные артефакты |

Полная карта модулей и правила импорта — `lambda/ARCHITECTURE.md`.

## Extraction plan

См. [`lambda/EXTRACTION.md`](lambda/EXTRACTION.md): port → contract-kit →
Memory → JSON/SQLite → переключение потребителей.

Статус: port, contract-kit и `MemoryStorage` уже в `hellen-storage`;
JSON/SQLite — следующий срез.

## Проверка

```bash
uv sync --extra dev
make check          # или: hellen check .
```
