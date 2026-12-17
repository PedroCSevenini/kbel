# Evaluation

Two scripts run `construct` on annotated documents and compare its
statements with the gold Wikidata triples:

| Script | Dataset | Gold triples |
|--------|---------|--------------|
| `scripts/evaluate_trex.py` | [T-REx](https://hadyelsahar.github.io/t-rex/) (`evaluation/dataset/re-nlg_0-10000.json`) | aligned automatically |
| `scripts/evaluate_docred.py` | [Linked-DocRED](https://github.com/alteca/Linked-DocRED), human-annotated splits only | annotated by humans, entities linked to Wikidata |

```bash
python scripts/evaluate_docred.py download                       # dev.json (once)

# one configuration
python scripts/evaluate_docred.py run --limit 50 --kb wikidata --extractor relik --disambiguator sim

# the same, resolving coreferences first
python scripts/evaluate_docred.py run --limit 50 --extractor relik --disambiguator sim --coreference fastcoref

# every combination, one file per configuration (--coreferences ",fastcoref" runs each with and without)
python scripts/evaluate_docred.py grid --limit 10 --kbs wikidata,wikidata-vdb \
    --extractors relik,mrebel,kggen,llm --disambiguators naive,sim,llm

python scripts/evaluate_docred.py summary evaluation/runs/docred/*.jsonl      # compare runs
python scripts/evaluate_docred.py show evaluation/runs/docred/<run>.jsonl dev-0003   # inspect a document
python scripts/evaluate_docred.py rediagnose evaluation/runs/docred/*.jsonl   # recompute the diagnosis
```

`evaluate_trex.py` has the same commands (except `download`). Plugin
options are `-E key=value` (extractor), `-D key=value` (disambiguator),
`-C key=value` (coreference) and `-K key=value` (knowledge base). LLM plugins use OpenRouter by default
(`OPENROUTER_API_KEY` or `LLM_API_KEY`, also read from `.env`); see
`run --help` for the model, endpoint, sampling, timeouts and the rest.

**What is compared.** Only Wikidata ids: statements and gold triples are
`(Q…, P…, Q…)`, so `http://` and `https://` IRIs, `entity/`, `wiki/` and
`prop/direct/` forms all count as the same id, and a candidate from another
namespace never matches.

**Literals.** The gold standards are entity–entity by default, so statements
whose value is a literal (date, number, string) or an unknown / absent value
are recorded (with `object_kind` and the stage `literal`) but left out of the
metrics. With `--include-literals` they are compared too, by value:
`time:1815-12-10`, `quantity:3000000`, `string:…`, `unknown`, `none`. T-REx
dates and DocRED dates and numbers (parsed from the text) are in the gold.

**Output.** Each document is one JSONL line with:

- the extracted triples, how each part was linked, and the statements;
- precision, recall and F1 at three levels: `strict` (subject, property and
  object), `entity_pair` (subject and object) and `entities`;
- the time of every stage (coreference, extraction, search and
  disambiguation; `busy_s`: sum of the calls, `active_s`: time with at least
  one call running), the time to the first statement and the total;
- the text after coreference resolution, when a resolver is used;
- the full trace of every coreference, extraction, search and
  disambiguation call.

**Safety.** Documents are written and fsynced as they finish; running the
same command again resumes where it stopped. The configuration is saved
next to the output and appending results of a different one is refused.
Outputs are locked while written and backed up before being replaced.

**Error diagnosis.** Each extracted triple is labelled with the stage where
it went wrong, and each missed gold triple with the reason:

| Stage | Meaning |
|-------|---------|
| `correct` | The statement is in the gold standard. |
| `extraction` | Subject or object is not an annotated entity: a pronoun, a literal (date, number) or an unannotated span. |
| `entity_search` | The right entity was not among the candidates. |
| `entity_disambiguation` | The right entity was a candidate, but another was chosen. |
| `inverted_direction` | Both entities are right, but the gold relation goes the other way. |
| `relation_not_in_gold` | Both entities are right, but the gold has no relation between them. |
| `property_search`, `property_disambiguation` | Right pair; the gold property was not a candidate, or was not chosen. |

## Results on DocRED

Strict F1 (micro) on the first 10 documents of the Linked-DocRED dev split
(124 gold triples), 10 candidates per mention, LLM plugins on
`openai/gpt-4o-mini`:

| Extractor | `wikidata` + naive | + sim | + llm | `wikidata-vdb` + naive | + sim | + llm | s/doc |
|-----------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `relik`  | 0.095 | 0.104 | **0.123** | 0.079 | 0.063 | 0.097 | 4–10 |
| `mrebel` | 0.108 | 0.103 | 0.118 | 0.075 | 0.058 | 0.090 | 11–17 |
| `llm`    | 0.032 | 0.041 | 0.057 | 0.019 | 0.024 | 0.024 | 14–32 |
| `kggen`  | 0.000 | 0.000 | 0.012 | 0.000 | 0.000 | 0.011 | 12–25 |

What the runs show:

- **Extraction dominates the errors.** Between 43% (`relik`) and 87%
  (`llm`) of the extracted triples have a subject or object that is not an
  annotated entity: descriptive spans, dates and numbers, pronouns. DocRED
  only annotates relations between named entities, so many of these are
  facts outside the gold standard rather than mistakes, and absolute
  scores are low for every configuration.
- **Extractors that speak Wikidata's vocabulary win.** `relik` and `mrebel`
  emit property labels (*headquarters location*), which the search resolves
  directly. Free-text predicates (*is based in*) rarely reach the right
  property.
- **`wikidata` is the better search for names**: the right entity is among
  the candidates of 81% of the annotated mentions, against 77% with
  `wikidata-vdb`. Only `wikidata-vdb` finds candidates for free-text
  predicates.
- **The `llm` disambiguator is the most accurate**, mostly with
  `wikidata-vdb`, where it picks the wrong candidate for 9% of the
  annotated mentions (naive 14%, sim 15%). It is also the slowest and the
  only one with a cost per mention. `naive` and `sim` are close.
- **`relik` + `wikidata` is the best trade-off**: the best scores at about
  4 seconds per document.

With 10 documents, a difference of 0.01 is one or two triples: read the
table for its trends, and run more documents (`--limit`) before drawing
finer conclusions.
