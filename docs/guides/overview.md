# Overview

KBEL turns text into **knowledge graph statements**. It extracts subject–predicate–object triples and links every part to the items and properties of a knowledge base such as Wikidata, producing [KIF](https://github.com/PUC-Behring-Institute-for-AI/kif) statements. The name comes from *Knowledge Base Entity Linking*, still one of its building blocks.

There are two ways to build statements:

- **The pipeline**: coreference resolution (optional) → triple extraction → candidate search → disambiguation. Each stage is a plugin and also works on its own.
- **A complete solution** (constructor): one plugin takes the text and writes the statements itself.

| Task | Call | Plugins |
|---|---|---|
| Knowledge graph construction | `kbel.construct(text)` | any pipeline, or `llm`, `mcp-agent` |
| Coreference resolution | `resolver.resolve(text)` | `fastcoref`, `spacy`, `maverick` |
| Triple extraction | `extractor.extract(text)` | `openie`, `mrebel`, `relik`, `relik-cie`, `kggen`, `kggen-cluster`, `llm`, `wikontic` |
| Entity linking and disambiguation | `kbel.link(mention)` | `naive`, `sim`, `llm` |
| Candidate retrieval | `kbel.candidates_lookup(mention)` | any KIF search backend |
| Evaluation | `scripts/evaluate_*.py` | T-REx, DocRED |

## Installation

KBEL requires Python 3.11–3.13.

```bash
pip install "kbel @ git+https://github.com/lapic-ufjf/kbel.git"
pip install "kbel[similarity,llm,mrebel] @ git+https://github.com/lapic-ufjf/kbel.git"
```

The base install has the `naive` disambiguator and the knowledge bases. Everything else is an extra.

| Extra | Enables | Notes |
|---|---|---|
| `similarity` | `sim` disambiguator | sentence-transformers |
| `llm` | `llm` disambiguator, extractor and constructor | LangChain (OpenAI-compatible APIs, Ollama) |
| `mcp` | `mcp-agent` constructor | LangChain 1.x and MCP adapters |
| `coreference` | `fastcoref` resolver | the model (~500 MB) is downloaded on first use |
| `mrebel` | `mrebel` extractor | PyTorch, Transformers |
| `openie` | `openie` extractor | needs Java; CoreNLP (~500 MB) is downloaded on first use |
| `relik` | `relik`, `relik-cie` | runs in its own Python 3.10/3.11 environment, created on first use |
| `kggen` | `kggen`, `kggen-cluster` | kg-gen (DSPy, LiteLLM) |
| `wikontic` | `wikontic` extractor | installed from a fork of Wikontic |
| `evaluation` | results notebook | pandas, matplotlib, jupyter |
| `dev` | tests and tooling | pytest, ruff |

The `spacy` and `maverick` resolvers need no extra: each is installed in its own Python 3.10/3.11 environment on first use. A missing optional dependency raises an `ImportError`.

## Quick start

```python
from kbel import KBEL, Mention

# entity linking
kbel = KBEL('wikidata', disambiguator='naive')
mention = Mention(term='Python', text='Python is a programming language created by Guido van Rossum.')
for result in kbel.link(mention, limit=1):
    print(result.entity, result.candidate.label, result.candidate.description)

# knowledge graph construction
kbel = KBEL('wikidata', disambiguator='sim', extractor='mrebel')
for statement in kbel.construct('Alan Turing was born on 23 June 1912 in London.'):
    print(statement)
```

Plugins are referred to by name; the ones shipped with KBEL are imported the first time their name is used.
