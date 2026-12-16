# Disambiguators

| Name | Strategy | Extra |
|------|----------|-------|
| `naive` | The candidate whose label is exactly the term, otherwise the first search result. No model, no cost. | — |
| `sim` | Embedding similarity between each candidate and the mention's sentence and context. | `similarity` |
| `llm` | An LLM chooses among the candidates, reading the sentence and its context. With `allow_none=True` it may also answer that none matches. | `llm` |

**`sim`** embeds each candidate as `"label: description"` and scores it with

```
  sentence_weight    · cos(sentence, candidate)
+ context_weight     · cos(context, candidate)
+ term_weight        · cos(term, label)
+ rank_weight        · 1 / (1 + position in the search results)
+ exact_match_weight · [label == term]
```

| Option | Default | |
|--------|---------|---|
| `model_name` | `BAAI/bge-small-en-v1.5` | Any sentence-transformers model. Lighter: `Snowflake/snowflake-arctic-embed-xs`, `sentence-transformers/static-retrieval-mrl-en-v1` (use `context_weight=0`). |
| `sentence_weight`, `context_weight`, `term_weight` | `1.0`, `0.75`, `0.0` | Weights of the similarities. |
| `rank_weight`, `exact_match_weight` | `0.2`, `0.1` | Prior on the search rank and bonus for an exact label. |
| `cache_size` | `50000` | Embeddings kept in memory. |
| `device`, `model` | automatic | Device, or an already loaded `SentenceTransformer`. |

```python
sim = Disambiguator('sim', model_name='Snowflake/snowflake-arctic-embed-xs', context_weight=1.0)
sim.scores(mention, candidates)          # the score of every candidate
```

**`llm`** takes a LangChain chat model, or the settings to build one (see
[Using LLMs](llms.md)). By default it always chooses a candidate. With
`allow_none=True` its prompt tells it not to guess and to answer `NONE` when no
candidate fits the sentence; the mention then gets no links. Use it when a
wrong link costs more than a missing one, for instance when people review the
links:

```python
Disambiguator('llm', model=chat_model, allow_none=True)
```
