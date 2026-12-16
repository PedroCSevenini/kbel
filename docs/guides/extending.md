# Extending KBEL

Subclass a base class with a `strategy_name`; the plugin is available by name once imported.

```python
from kbel import Disambiguator, DisambiguationResult, Triple, TripleExtractor

class LongestDescription(Disambiguator, strategy_name='longest'):
    def _disambiguate(self, mention, candidates, limit, *args, **kwargs):
        ranked = sorted(candidates, key=lambda c: len(c.description or ''), reverse=True)
        return [DisambiguationResult(candidate=c) for c in ranked[:limit]]

class IsA(TripleExtractor, strategy_name='is-a'):
    def __init__(self, strategy_name, **kwargs):
        super().__init__(**kwargs)

    def _extract(self, text, prompt=None):
        subject, _, rest = text.partition(' is a ')
        if rest:
            yield Triple(subject.strip(), 'instance of', rest.strip(' .'))
```

| Base class | Implement | Optional |
|---|---|---|
| `TripleExtractor` | `_extract` | `_aextract`, `_extract_batch`, `batch_size`, `unit`, `max_unit_words` |
| `Disambiguator` | `_disambiguate` | `_adisambiguate` |
| `CoreferenceResolver` | `_clusters` or `_resolve_batch` | |
| `Constructor` | `_construct` or `_aconstruct` | |

Default async versions run the sync hooks in worker threads, so they must be thread-safe. New knowledge bases are KIF `Search` plugins.

A constructor reaches its instance through `self.kbel`. A hybrid solution can extract triples itself and leave linking to KBEL with `self.kbel.aconstruct_with(text, extract)`, where `extract(texts)` returns the triples of each text.
