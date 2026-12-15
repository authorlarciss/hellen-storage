# Extraction plan: hellen-storage из hellen-axis

Статус: первый узкий срез (scaffold + port + compatibility adapter).

## Цель

`storage` — отдельный проект и владелец физического хранения. `axis` —
только абстрактная модель (оси, фасеты, запросы, валидация); он не должен
знать Memory/JSON/SQLite.

## Текущее состояние

В `hellen-axis` сейчас находятся:

- `IStorageEngine` и `IReferenceIndex`/`ISimilarityIndex`-порты;
- `MemoryStorage`, `JsonStorage`, `SqliteStorage`;
- `DeltaResolver` и contract-kit (`run_storage_contract` и др.);
- axis DTO (`Entity`, `StorageSchema`, `Query`, `KindPolicy`, ...).

Этот срез **не меняет** `hellen-axis`: его API, тесты и реализации
остаются рабочими.

## Срез 1 (сделано здесь)

1. `hellen-storage` создан через `hellen-omicron`.
2. `hellen_storage.alpha.public.storage` определяет собственный порт
   `IStorageEngine` (контракт совместим с текущим axis storage).
3. `hellen_storage.delta.public.axis_compat.AxisStorageAdapter` —
   compatibility adapter: реализует новый порт поверх существующего
   `hellen_axis.IStorageEngine`.
4. Тесты:
   - порт импортируется и adapter реализует его;
   - adapter проходит существующий `hellen_axis` storage contract;
   - старые тесты `hellen-storage` не сломаны.

Срез 1 намеренно не копирует Memory/JSON/SQLite: это extraction, а не
дублирование.

## Следующие срезы

### Срез 2: перенести контрактные наборы

- перенести/адаптировать `run_storage_contract` (и при необходимости
  reference/similarity contract) в `hellen-storage`;
- contract-kit не должен импортировать физические реализации;
- `hellen-axis` оставляет старый contract-kit как deprecated re-export на
  время миграции.

### Срез 3: перенести MemoryStorage

- перенести `MemoryStorage` в `hellen_storage.delta`;
- параметризовать контрактные тесты;
- сравнить поведение с axis-версией (revisions, tombstones, artifacts,
  references, policies);
- axis-версию оставить re-export/обёрткой до переключения потребителей.

### Срез 4: JSON/SQLite

- перенести `JsonStorage`/`SqliteStorage` и codec-зависимости;
- проверить персистентность schema/kind_policies/artifacts;
- не менять snapshot-семантику на этом шаге.

### Срез 5: переключить потребителей

- `agora`/`runtime`/`hellen-agent` подключают `hellen-storage` через порт;
- `hellen-axis` перестаёт импортировать физические implementations;
- после миграции удалить/пометить deprecated `hellen_axis.delta` storage.

## Зависимости

До завершения extraction:

```text
hellen-axis (DTO/validation/query)
        ↑
hellen-storage (port + physical implementations)
```

`hellen-axis` не должен импортировать `hellen-storage`. Порт storage
зависит от DTO axis; это направление сохраняется.

## Риски

- дублирование порта на время миграции;
- contract-kit использует axis DTO и реализации — нужно разделить;
- `hellen-axis.Core`/bootstrap сейчас собирает memory storage; при
  extraction его нужно переключить или оставить deprecated;
- JSON/SQLite codec живёт в `hellen_axis.iota`, его перенос — отдельный
  шаг;
- нельзя ломать `hellen-agora`/`hellen-runtime` до их переключения.
