# Development

```bash
pip install -e ".[dev,similarity,llm,mcp,mrebel,kggen,coreference,evaluation]"
make test
make license-check
make license-add
make evaluate ARGS="--limit 20 --extractor mrebel"
make evaluate-docred ARGS="--limit 10 --extractor relik"
```

| Path in `src/kbel/` | Contents |
|---|---|
| `core/` | `KBEL`, data classes, text splitting, literal parsers |
| `search/` | `wikidata-vdb` search |
| `constructors/` | base class, `llm`, `mcp-agent` |
| `coreference/` | `fastcoref`, `spacy`, `maverick` |
| `disambiguators/` | `naive`, `sim`, `llm` |
| `extractors/` | `openie`, `mrebel`, `relik`, `kggen`, `llm`, `wikontic` |

## Limitations

- Subjects are always items; statements have no qualifiers, references or ranks; lexeme values are not supported.
- Literal parsing handles English dates and numbers, without ranges or relative dates.
- A property with no reported datatype is treated as an item property.
- In the pipeline, sentence-based extractors read sentences independently; without coreference resolution they may return pronouns.
- Sentence splitting is a regex heuristic.
- Constructors do not check statements against the base's facts; `llm` does not check identifiers at all.

## License

KBEL is released under Apache-2.0. Third-party components keep their licenses: Wikontic is MIT; mREBEL weights and ReLiK are CC BY-NC-SA 4.0 and Maverick is CC BY-NC 4.0 (non-commercial); Stanford CoreNLP, run as a separate process, is GPL-3.0.
