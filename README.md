<h1 align="center">KBEL</h1>

<p align="center">
  <b>Knowledge graph construction from text</b>
</p>

<p align="center">
  <a href="https://lapic-ufjf.github.io/kbel/">Documentation</a> ·
  <a href="https://lapic-ufjf.github.io/kbel/api/kbel/">API reference</a>
</p>

<p align="center">
  <img alt="Python 3.11–3.13" src="https://img.shields.io/badge/python-3.11%E2%80%933.13-blue">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-green">
  <img alt="Status: alpha" src="https://img.shields.io/badge/status-alpha-orange">
</p>

KBEL turns text into [KIF](https://github.com/PUC-Behring-Institute-for-AI/kif)
statements linked to knowledge bases such as Wikidata. Coreference resolution,
triple extraction, entity linking and disambiguation are plugins that work as a
pipeline or on their own.

<p align="center">
  <img src="docs/assets/kbel.svg" alt="KBEL turns text into KIF statements through a pipeline or a complete solution" width="880">
</p>

## Installation

Requires Python 3.11–3.13.

```bash
pip install "kbel[similarity,mrebel] @ git+https://github.com/lapic-ufjf/kbel.git"
```

Each plugin has its own extra (`similarity`, `llm`, `mcp`, `mrebel`, ...): see
[installation](https://lapic-ufjf.github.io/kbel/guides/overview/#installation).

## Quick start

Build a knowledge graph with the pipeline:

```python
from kbel import KBEL

kbel = KBEL('wikidata', disambiguator='sim', extractor='mrebel')

for statement in kbel.construct('Alan Turing was born on 23 June 1912 in London.'):
    print(statement)
# Statement(Item(wd:Q7251), ValueSnak(Property(wd:P569, TimeDatatype()), Time(1912-06-23, DAY)))
# Statement(Item(wd:Q7251), ValueSnak(Property(wd:P19, ItemDatatype()), Item(wd:Q84)))
```

Or let a complete solution do it, with any LangChain chat model:

```python
from kbel import KBEL, Constructor

kbel = KBEL('wikidata', constructor=Constructor('llm', model=chat_model))        # model only
kbel = KBEL('wikidata', constructor=Constructor('mcp-agent', model=chat_model))  # Wikidata MCP agent
```

Each task also works alone:

```python
from kbel import KBEL, CoreferenceResolver, Mention, TripleExtractor

CoreferenceResolver('fastcoref').resolve('Marie Curie was born in Warsaw. She won the Nobel Prize.')

list(TripleExtractor('mrebel').extract('Marie Curie was born in Warsaw.'))

KBEL('wikidata', disambiguator='sim').link(
    Mention(term='Python', text='Python is a programming language.'), limit=1)
```

## Documentation

| Guide | Contents |
|-------|----------|
| [Pipeline](https://lapic-ufjf.github.io/kbel/guides/pipeline/) | linking, extraction, statements, iterators, async |
| [Complete solutions](https://lapic-ufjf.github.io/kbel/guides/constructors/) | `llm`, `mcp-agent`, your own |
| [Triple extraction](https://lapic-ufjf.github.io/kbel/guides/extractors/) | the extractors and their options |
| [Coreference](https://lapic-ufjf.github.io/kbel/guides/coreference/) | the resolvers and their options |
| [Disambiguators](https://lapic-ufjf.github.io/kbel/guides/disambiguators/) · [Knowledge bases](https://lapic-ufjf.github.io/kbel/guides/knowledge_bases/) | linking choices |
| [Extending](https://lapic-ufjf.github.io/kbel/guides/extending/) | writing plugins |
| [Evaluation](https://lapic-ufjf.github.io/kbel/guides/evaluation/) | T-REx and DocRED, with results |
| [HTTP API](https://lapic-ufjf.github.io/kbel/guides/http_api/) | KBEL as a service (FastAPI, Docker) |

The sources are in [`docs/`](./docs); preview them with
`pip install -e ".[docs]" && mkdocs serve`.

## Development

```bash
pip install -e ".[dev,similarity,llm,mcp,mrebel]"
make test
make license-check
```

## License

[Apache-2.0](./LICENSE). Some third-party models and tools are non-commercial or
GPL: see [licenses](https://lapic-ufjf.github.io/kbel/guides/development/#license).
