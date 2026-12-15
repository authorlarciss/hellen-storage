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

## Статус

- Срез 1: port + compatibility adapter — **сделано**.
- Срез 2: contract-kit перенесён в `hellen_storage.iota.public.contract_kit`
  (storage/reference/similarity/policy/provider) — **сделано**.
- Срез 3: `MemoryStorage` перенесён в
  `hellen_storage.delta.public.memory` — **сделано**; тесты идут через
  новый порт и собственный contract-kit.
- Срез 4: `JsonStorage`, `SqliteStorage`, codec и `StorageResolver`
  перенесены в `hellen-storage` — **сделано**; тесты через новый порт и
  storage contract-kit.
- Потребители (`hellen-harness`, `hellen-agora`) переключаются на
  `hellen_storage`; `hellen-axis` storage/contract-kit пока остаются
  legacy-совместимостью; обратного импорта `hellen-storage` нет.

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

### Срез 2: contract-kit

Сделано:

- `hellen_storage.iota.public.contract_kit` содержит
  `run_storage_contract`, `run_policy_contract`,
  `run_reference_index_contract`, `run_similarity_index_contract`,
  `run_provider_contract`;
- контрактные типы используют новые `hellen_storage` ports;
- embeddings-утилиты скопированы в `hellen_storage.iota.public.embeddings`;
- `hellen-axis` contract-kit остаётся legacy-версией до переключения
  потребителей.

### Срез 3: MemoryStorage

Сделано:

- `hellen_storage.delta.public.memory.MemoryStorage` реализует новые
  `IStorageEngine`, `IReferenceIndex`, `ISimilarityIndex`;
- `StorageResolver.make_memory_storage`;
- тесты через новый порт и storage contract-kit;
- `MemoryStorage` пока импортирует embeddings из
  `hellen_axis.psi.contracts.iota` — это остаток до переноса embeddings
  в следующий срез.
- `JsonStorage`/`SqliteStorage` перенесены, codec — в
  `hellen_storage.iota.public.codec`.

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
