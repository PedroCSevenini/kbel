# Knowledge bases

Knowledge bases are [KIF](https://github.com/PUC-Behring-Institute-for-AI/kif)
`Search` plugins. Pass a name, or a configured `Search` instance.

| Name | Backend | Notes |
|------|---------|-------|
| `wikidata` | Wikidata API search (`wbsearchentities`) | Fast and precise for names and property labels. It matches labels and aliases, so it finds little for free-text predicates such as *is based in*. |
| `wikidata-vdb` | [Wikidata Vector Database](https://wd-vectordb.wmcloud.org) (semantic search) | Finds candidates for any phrase, including free-text predicates. Less precise for short names. `rerank=True` reorders the results with a cross-encoder (slower). |
| `wikidata-ddgs` | Wikidata pages found through DuckDuckGo | |
| `dbpedia` | DBpedia Lookup | |
| `pubchem` | PubChem (chemistry) | |
| `empty` | No results | Offline tests. |

```python
from kif_lib.search import Search

kbel = KBEL(Search('wikidata-vdb', limit=20, rerank=True), disambiguator='sim', search_limit=20)
```

`sorted(Search.registry)` lists every backend available.
