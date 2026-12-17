# Triple extraction

| Name | Approach | Predicates | Extra |
|------|----------|------------|-------|
| `mrebel` | [mREBEL](https://github.com/Babelscape/rebel), a multilingual seq2seq model | Wikidata property labels | `mrebel` |
| `relik` | [ReLiK](https://github.com/SapienzaNLP/relik) relation extraction (retriever + reader) | Wikidata property labels | `relik` |
| `relik-cie` | ReLiK closed information extraction: entity linking + relations | Wikidata property labels | `relik` |
| `openie` | Stanford OpenIE (rule based, CoreNLP) | phrases of the text | `openie` |
| `kggen` | [KGGen](https://github.com/stair-lab/kg-gen): an LLM finds the entities, then the relations among them | free text | `kggen` |
| `kggen-cluster` | KGGen + clustering of equivalent entities | free text | `kggen` |
| `llm` | A prompted LLM | Wikidata property labels when one fits, else free text | `llm` |
| `wikontic` | [Wikontic](https://github.com/screemix/Wikontic): LLM extraction refined against a Wikidata ontology (structured, default) or without it | Wikidata property labels (structured) | Wikontic |

## `mrebel`: 18 languages, runs locally

```python
TripleExtractor('mrebel', source_language='pt_XX', num_beams=6)
```

| Option | Default | |
|--------|---------|---|
| `model_name` | `Babelscape/mrebel-large` | |
| `source_language` | `en_XX` | `ar_AR`, `ca_XX`, `de_DE`, `el_EL`, `en_XX`, `es_XX`, `fr_XX`, `hi_IN`, `it_IT`, `ja_XX`, `ko_KR`, `nl_XX`, `pl_PL`, `pt_XX`, `ru_RU`, `sv_SE`, `vi_VN`, `zh_CN` |
| `num_beams`, `num_return_sequences` | `3`, all beams | More beams give more, noisier triples. |
| `split_sentences` | `True` | Run the model on each sentence (it finds more triples). |
| `batch_size` | `8` | Sentences per forward pass. |
| `max_input_length`, `max_output_length` | `256` | Tokens. |
| `device` | automatic | `cpu`, `cuda`, `mps`. |

The model weights are CC BY-NC-SA 4.0 (non-commercial).

## `relik`, `relik-cie`: fast and accurate, in its own environment

```python
TripleExtractor('relik', model_name='relik-ie/relik-relation-extraction-small', min_confidence=0.5)
TripleExtractor('relik-cie', use_entity_titles=True, keep_unlinked=False)
```

ReLiK pins torch 2.3, which has no build for recent Pythons, so KBEL runs it
in a separate process with its own interpreter: `~/.kbel/relik-venv`,
created on first use from a Python 3.10 or 3.11 found on the system, or the
one given by `python=` or the `KBEL_RELIK_PYTHON` variable.

`relik` returns subject and object as written in the text. `relik-cie` also
links them to Wikipedia and can return the page titles (*NBA* → *National
Basketball Association*), which makes the search much less ambiguous; its
entity index is large (about 8 GB, loaded in memory).

| Option | Default | |
|--------|---------|---|
| `model_name` | `relik-ie/relik-relation-extraction-large`, `relik-ie/relik-cie-large` | |
| `python` | automatic | Interpreter with `relik` installed. |
| `device`, `precision` | `cpu` | `cuda`, `mps`; `16`, `bf16`. |
| `top_k`, `window_size`, `window_stride`, `reader_batch_size` | ReLiK's | Retrieval and reading. |
| `min_confidence` | `0.0` | Drop triples below this confidence. |
| `batch_size` | `8` | Sentences per call. |
| `use_entity_titles`, `keep_unlinked` | `True`, `True` | `relik-cie` only. |
| `auto_install`, `request_timeout`, `worker` | `True`, none | Environment creation, call timeout, a shared `ReLiKWorker`. |

`extractor.annotate(texts)` returns ReLiK's raw spans and triplets, and
`extractor.close()` stops the process. ReLiK is CC BY-NC-SA 4.0
(non-commercial).

## `openie`: rule based and deterministic, English only

```python
with TripleExtractor('openie', resolve_coref=True) as extractor:
    triples = list(extractor.extract('Alan Turing was born in London. He studied at Cambridge.'))
```

Needs only Java. A running CoreNLP server is reused; otherwise CoreNLP is
located (`corenlp_home`, `CORENLP_HOME`, `~/.stanfordnlp_resources`),
downloaded if missing, started, and stopped by `close()` or at exit.

| Option | Default | |
|--------|---------|---|
| `resolve_coref` | `True` | Replace pronouns by their antecedent (*He* → *Alan Turing*). Slower first call. |
| `remove_citations`, `remove_parentheticals` | `True` | Strip `[38]` and parenthesized asides, which break the parse. |
| `remove_subsumed` | `True` | Keep one triple per fact among OpenIE's variants. |
| `min_object_chars` | `2` | Drop triples with a shorter object. |
| `host`, `port`, `corenlp_home`, `auto_download`, `memory`, `server` | `localhost`, `9000`, …, `4G` | The CoreNLP server. |
| `properties` | — | CoreNLP properties, merged over the defaults. |

## `kggen`, `kggen-cluster`: LLM extraction through DSPy and LiteLLM

```python
TripleExtractor('kggen', model='openrouter/openai/gpt-4o-mini')             # OPENROUTER_API_KEY
TripleExtractor('kggen-cluster', model='ollama_chat/llama3.1',
                api_base='http://localhost:11434', batch_size=16, context='biographies')
```

`kggen-cluster` merges the names of the same entity across a batch of
sentences (*Turing*, *Alan Turing*), which costs extra LLM calls.
Predicates are only merged with `cluster_edges=True`, since small models
over-merge them.

| Option | Default | |
|--------|---------|---|
| `model` | `openrouter/openai/gpt-4o-mini` | Any LiteLLM model string. |
| `api_key`, `api_base` | provider's variable | |
| `temperature`, `max_tokens` | `0.0`, `4000` | |
| `cache` | `False` | Reuse DSPy's cached answers. |
| `batch_size`, `max_workers` | `8`, `8` | Sentences per call, sent concurrently. |
| `cluster_edges`, `context` | `False`, `''` | `kggen-cluster` only. |

## `llm`: a prompted LLM

```python
extractor = TripleExtractor('llm', model=chat_model)
list(extractor.extract(text))
list(extractor.extract(text, prompt='Extract only family relations. Answer with a JSON list of '
                                    '{"subject": ..., "predicate": ..., "object": ...}.'))
```

The default prompt asks for Wikidata property labels as predicates. A custom
`prompt` replaces it; the answer can be one `subject: … | predicate: … |
object: …` per line, or a JSON list.

## `wikontic`: LLM extraction refined against the Wikidata ontology

```python
extractor = TripleExtractor('wikontic')                     # structured (default): needs OPENROUTER_API_KEY / LLM_API_KEY
extractor = TripleExtractor('wikontic', structured=False)   # dynamic mode, no ontology

kbel = KBEL('wikidata', disambiguator='sim', extractor='wikontic')   # in the construction pipeline
list(extractor.extract(text))   # [Triple('Steven Paul Jobs', 'date of birth', 'February 24, 1955'), ...]
extractor.extract_raw(text)   # the model's answer before any refinement: types and qualifiers too
```

[Wikontic](https://github.com/screemix/Wikontic) (EACL 2026) extracts
triplets with an LLM and refines them. In the **structured** mode (the
default) entity types and relations are matched to Wikidata classes and
properties, entity names are consolidated, and only the triplets that
satisfy the property constraints are kept: relations come out as Wikidata
property labels (*date of birth*). With `structured=False` (the *dynamic*
mode) there is no ontology: names and relations are only aligned with
those already extracted for the sample. Question answering is not used.

The triples are names, so KBEL's search and disambiguation link them as
with any extractor. Sentences are extracted in groups of `batch_size`; the
sentences of a group are one Wikontic sample and share entity names.
Each text costs several LLM calls, so it is slow. In the structured mode
`workers` (default 8) runs Wikontic's **parallel pipeline**: the types and
relations of all the triplets of a text are refined concurrently, and so are
the entity names in groups that can never merge with each other; the
`batch_size` groups of a document are processed concurrently too.
`workers=1` is the sequential pipeline. The gain is moderate with the
default in-memory Qdrant, whose property retrieval (about 1 s per triplet) is
serialized: a Qdrant server or MongoDB Atlas is faster. Qualifiers are not
returned as triples.

The structured mode embeds the ontology with `facebook/contriever` when the
extractor is created, which takes a few minutes on a CPU. With the default
in-memory Qdrant that happens once per process; for repeated use give a
persistent database (`backend='mongodb'` or a Qdrant server in
`qdrant_url`) and `reuse_ontology=True`, or a ready `ontology_db`.

| Option | Default | |
|--------|---------|---|
| `structured` | `True` | Wikidata ontology, or the dynamic mode. |
| `model`, `api_key`, `base_url`, `proxy` | `openai/gpt-4o-mini`, env, OpenRouter | OpenAI-compatible LLM. The key is read from `OPENROUTER_API_KEY`, `LLM_API_KEY`, `OPENROUTER_KEY`, `KEY` or `OPENAI_API_KEY`. |
| `language` | `en` | `en` or `ru`: Wikontic's prompts and ontology. |
| `batch_size` | `2` | Units (paragraphs) per Wikontic sample; samples run concurrently, so smaller is faster and larger shares entity names across more sentences. |
| `workers` | `8` | Threads of Wikontic's parallel pipeline (structured mode); `1` is the sequential one. |
| `backend`, `qdrant_url`, `mongo_uri` | `qdrant`, `:memory:` | Vector database. |
| `reuse_ontology` | `False` | Keep an ontology database that already exists. |
| `mappings_dir` | Wikontic's, or `WIKONTIC_MAPPINGS_DIR` | Its ontology mapping files, only if the installed Wikontic lacks them. |
| `unidecode` | `False` | Transliterate names to ASCII (Wikontic's default for English); off so names keep their accents and match the knowledge base. |
| `include_ontology_filtered` | `False` | Also return the triplets that violate the ontology (structured). |
| `ontology_db`, `triplets_db`, `extractor`, `inference` | — | Ready Wikontic objects. |

The `pip install "kbel[wikontic]"` extra installs Wikontic from a fork
(`marcelomachado/Wikontic`, branch `main`) that includes the ontology
mappings and the Russian prompts in the package. The PyPI release is
outdated, and the upstream package misses those files, which makes the
ontology creation fail with *Ontology mappings directory not found*.
