# Data model

All importable from `kbel`.

| Object | Fields |
|---|---|
| `Mention` | `term`, `text`, `context`, `entity_type`, `language`, `start`, `end`, `metadata` |
| `EntityType` | `ITEM`, `PROPERTY` |
| `Candidate` | `iri`, `label`, `id`, `description`, `aliases`, `metadata`, `datatype` |
| `DisambiguationResult` | `candidate`, `score` |
| `LinkResult` | `entity`, `candidate`, `score`, `is_literal` |
| `Triple` | `subject`, `predicate`, `object` |
