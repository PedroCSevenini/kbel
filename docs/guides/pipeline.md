# Pipeline

A `KBEL` object combines a knowledge base, a disambiguator and an extractor.
Only the knowledge base is required; each method needs the parts it uses.

```python
from kbel import KBEL, Disambiguator, TripleExtractor

kbel = KBEL('wikidata', disambiguator='sim', extractor='mrebel', coreference='fastcoref',
            search_limit=10)

kbel.knowledge_base = 'wikidata-vdb'                      # by name ...
kbel.disambiguator = Disambiguator('sim', context_weight=1.0)   # ... or configured
kbel.extractor = TripleExtractor('mrebel', num_beams=6)
```

| Method | Input → output | Needs |
|--------|----------------|-------|
| `candidates_lookup` | mention → candidates of the knowledge base | — |
| `link` | mention → ranked linked entities | disambiguator |
| `resolve_coreference` | text → text with the coreferences made explicit | coreference (optional) |
| `extract` | text → triples (iterator) | extractor |
| `extract_and_link` | text → triples, each part with its ranked links (iterator) | extractor, disambiguator |
| `link_many` | mentions → their ranked links (iterator) | disambiguator |
| `construct` | document → KIF statements (iterator) | extractor, disambiguator |

The coreference resolver is optional. When configured, every method that
takes a text resolves it **first**, before splitting and extracting.

## Look up candidates

```python
from kbel import Mention

mention = Mention(term='Python', text='Python is a programming language.')
for c in kbel.candidates_lookup(mention, limit=3):
    print(c.iri, c.label, '-', c.description)
# http://www.wikidata.org/entity/Q28865 Python - general-purpose programming language
# http://www.wikidata.org/entity/Q271218 Python - genus of reptiles
# http://www.wikidata.org/entity/Q184018 python - family of snakes
```

Transient failures of the knowledge base (HTTP 429 and 5xx, network errors)
are retried with exponential backoff, honouring `Retry-After`. Tune it with
`kbel.search_retries` (default 6) and `kbel.search_backoff` (default 1 s).

## Link a mention

`link` searches the candidates and ranks them with the disambiguator.
`search_limit` is how many candidates are retrieved, `limit` how many
results are returned.

```python
kbel.disambiguator = 'sim'
for r in kbel.link(mention, search_limit=10, limit=3):
    print(r.candidate.label, '-', r.candidate.description, round(r.score, 3))
# Python - general-purpose programming language 1.124
# Python - genus of reptiles 0.957
# python - family of snakes 0.886
```

A mention can carry more than its sentence. `context` (for instance the
paragraph) is used by the `sim` and `llm` disambiguators to resolve
pronouns, abbreviations and ambiguous names:

```python
Mention(term='It', text='It was first released in 1991.',
        context='Python was created by Guido van Rossum. It was first released in 1991.',
        language='en')
```

Properties are linked the same way:

```python
from kbel import EntityType

Mention(term='place of birth', text='Marie Curie was born in Warsaw.',
        entity_type=EntityType.PROPERTY)
```

## Extract triples

`extract` is an **iterator**: the text is split into units, they are
extracted concurrently, and each triple is yielded, in text order, as soon
as its unit is done. The unit is a property of the extractor: **sentences**
for models trained on single sentences (`openie`, `mrebel`, `relik`) and
**paragraphs** for LLM-based extractors (`llm`, `kggen`, `wikontic`), which
need fewer calls and tokens that way and see more context. Override it per
call with `unit='sentence'` or `unit='paragraph'`; paragraphs longer than
the extractor's `max_unit_words` (250 for the LLM ones) are cut between
sentences.

```python
kbel.extractor = 'mrebel'

for triple in kbel.extract('Marie Curie was born in Warsaw. She won the Nobel Prize in 1903.'):
    print(triple)
# Triple(subject='Marie Curie', predicate='place of birth', object='Warsaw')
# ...

triples = list(kbel.extract(text))        # all at once
```

`extract(text, language=None, max_concurrency=8, prompt=None, graph=None,
graph_path=None)`. Any extractor can draw its triples as a graph when the
iteration ends (needs [GraphViz](https://graphviz.org); the format follows
the extension: `png`, `svg`, `pdf`, or `dot`, which needs no GraphViz):

```python
list(kbel.extract(text, graph=True, graph_path='graph.svg'))
TripleExtractor.to_graphviz(triples, 'graph.dot')
```

To extract from a single string with the extractor itself, without
splitting or coreference, use `extractor.extract(text)`: like the rest of
the API it returns an iterator, so the triples arrive as they are found
(`list(extractor.extract(text))` for all of them).

## Extract and link

`extract_and_link` is an iterator too. It yields each triple with the
ranked links of its subject, predicate and object:

```python
for triple, (subjects, predicates, objects) in kbel.extract_and_link(
        'Alan Turing was born on 23 June 1912 in London.', limit=1):
    print(triple, subjects[0].entity, predicates[0].entity, objects[0].entity)
# Triple(subject='Alan Turing', predicate='date of birth', object='23 June 1912')
#   Item(wd:Q7251) Property(wd:P569, TimeDatatype()) Time(1912-06-23, DAY)
# Triple(subject='Alan Turing', predicate='place of birth', object='London')
#   Item(wd:Q7251) Property(wd:P19, ItemDatatype()) Item(wd:Q84)
```

The **object** is resolved according to the datatype of the linked
predicate: an item property links it like the subject; a date, number,
string or URL property parses it (`LinkResult.is_literal` is true, and
`entity` is the KIF `Time`, `Quantity`, `String`, …); an object that says
the value is unknown or that there is none has no links. A part that cannot
be linked gets an empty list; the other parts are not lost. Mentions are
linked concurrently and identical mentions only once.

Dates and numbers are read in English and in Portuguese: month names of both
are always understood (*23 June 1912*, *7 de novembro de 1867*, *novembro de
1867*, *década de 1990*), and with `language='pt'` numbers follow the
Portuguese format (*1.234,5*, *1,5 m*, *3 milhões*) and dates may be written
*15/03/2020*.

## Link triples extracted elsewhere

An application that extracts the triples itself (with its own prompt, or
keeping where each triple is in the text) can leave the alignment to KBEL with
`link_triples`. Each item is `(triple, sentence, context)`, and each triple is
linked exactly as in `extract_and_link`, the object by the predicate's datatype:

```python
from kbel import Triple

items = [(Triple('Marie Curie', 'place of birth', 'Warsaw'),
          'Marie Curie nasceu em Varsóvia em 7 de novembro de 1867.', None),
         (Triple('Marie Curie', 'date of birth', '7 de novembro de 1867'),
          'Marie Curie nasceu em Varsóvia em 7 de novembro de 1867.', None)]
for triple, (subjects, predicates, objects) in kbel.link_triples(items, language='pt', limit=1):
    print(triple.object, objects[0].entity)
# Warsaw Item(wd:Q270)
# 7 de novembro de 1867 Time(1867-11-07, DAY)
```

Over HTTP, `POST /link-triples` also returns the search results of each part
(what a reviewer can choose from).

## Resolve coreferences

Most extractors work on one sentence at a time, so *"She won the Nobel
Prize"* is extracted with the subject *She*, which no knowledge base can
link. A **coreference resolver** rewrites the text first, replacing the
pronouns by the entity they refer to:

```python
kbel.coreference = 'fastcoref'            # needs: pip install "kbel[coreference]"

kbel.resolve_coreference('Alan Turing was a British mathematician. He worked at Bletchley Park.')
# 'Alan Turing was a British mathematician. Alan Turing worked at Bletchley Park.'
```

From then on `extract`, `extract_and_link` and `construct` resolve the text
before anything else, so extractors and disambiguators
see names instead of pronouns. See [Coreference resolvers](coreference.md).

## Build statements from a document

`construct` is the complete pipeline:

1. the coreferences of the text are resolved, if a resolver is configured;
2. the text is split into paragraphs (blank lines) and, for sentence-based
   extractors, sentences;
3. triples are extracted from every unit (sentence or paragraph, see
   [Extract triples](#extract-triples)), in batches for the extractors that
   support them;
4. each triple becomes three mentions: subject and object as items, the
   predicate as a property. The unit is the mention's `text` and, for
   sentences, the paragraph the `context`;
5. the subject and the predicate are searched and disambiguated. Mentions
   with the same term share one search, and identical mentions are linked
   once;
6. the object depends on the **datatype of the linked property** (see the
   table below);
7. each resolved triple becomes a KIF statement.

```python
for statement in kbel.construct(document, language='en', search_limit=10, max_concurrency=8):
    print(statement)

statements = list(kbel.construct(document))      # all at once
```

**What a statement holds.** KIF statements are not always `item` values: the
value depends on the property, and the snak may state that there is no
value. KBEL reads the datatype of the property it linked (Wikidata
properties carry it) and builds:

| Property datatype | Object in the text | Statement |
|-------------------|--------------------|-----------|
| item (or unknown) | `London` | `ValueSnak(property, Item)`: the object is linked like the subject |
| property | `place of birth` | `ValueSnak(property, Property)` |
| time | `23 June 1912`, `1st of April 2006`, `June 2010`, `1903`, `1990s`, `1912-06-23` | `ValueSnak(property, Time)` with the precision that was written (day, month, year, decade) |
| quantity | `3 million`, `1,234.5`, `twelve`, `78 kilograms` | `ValueSnak(property, Quantity)`; a unit (*kilograms*) is linked to an item |
| string, external id | `Lady Lovelace` | `ValueSnak(property, String)` / `ExternalId` |
| monolingual text | `Ada Lovelace` | `ValueSnak(property, Text)` in the mention's language |
| url | `https://example.org` | `ValueSnak(property, IRI)` |
| any | `unknown`, `unknown value`, `some value` | `SomeValueSnak(property)` |
| any | `none`, `no value`, `nobody`, `n/a` | `NoValueSnak(property)` |

Literals are parsed, not searched: no knowledge-base call is made for them.
A triple whose object cannot be read (a date that is not a date), whose
unit cannot be linked, or whose subject or property cannot be linked, is
skipped. The default LLM extraction prompt asks the model to write
`unknown value` / `no value` when the text says so. The parsers are in
`kbel.core.values`.

`construct` is lazy and concurrent. Statements are yielded in text order,
each as soon as its triple is resolved, while the rest of the document is
processed in the background (at most `max_concurrency` extraction, search
and disambiguation calls at a time, earlier units first). Nothing waits for
the whole text or for the whole batch: the triples of a unit are searched
and disambiguated while the following units are still being extracted. Stopping the
iteration cancels the pending work, and repeated statements are yielded
once.

## Iterators

Every process that handles many items is an **iterator**, like
`construct`. Results arrive in order, each as soon as it is ready, while the
rest is processed concurrently (`max_concurrency` calls at a time, earlier
items first); closing the iterator cancels the pending work. All of them
work in Jupyter, and each has an async twin (`a…`, used with `async for`).

| Iterator | Yields | Processes |
|----------|--------|-----------|
| `construct(text)` | KIF `Statement`s | resolve → split → extract → link |
| `extract(text)` | `Triple`s, unit by unit | resolve → split → extract |
| `extract_and_link(text, limit=10)` | `(triple, (subject_links, predicate_links, object_links))` | resolve → split → extract → link |
| `link_many(mentions, limit=10)` | `(mention, links)` | search + disambiguate many mentions |
| `extractor.iter_extract_batch(texts)` | the list of triples of each text | extract a stream of texts |
| `resolver.iter_resolve(texts)` | each resolved text | resolve a stream of texts |

```python
for triple in kbel.extract(document):                  # first triples in seconds,
    print(triple)                                      # not after the whole document

for triple, (subjects, predicates, objects) in kbel.extract_and_link(document, limit=3):
    print(triple, [r.candidate.label for r in subjects])

for mention, links in kbel.link_many(mentions, limit=1):
    print(mention.term, '→', links[0].candidate.iri if links else None)

async for triple in kbel.aextract(document):           # in async code
    ...
```

`extract` and `extract_and_link` split the text like `construct` (each
triple is linked with its sentence and paragraph as context). A part that
cannot be linked has an empty list.

## Async API

Every method has an async version, and so do the plugins. LLM plugins call
the model asynchronously; the others run in worker threads, so the event
loop is never blocked. The sync methods use the same machinery and also
work inside Jupyter.

| Sync | Async |
|------|-------|
| `kbel.candidates_lookup(mention)` | `await kbel.acandidates_lookup(mention)` |
| `kbel.link(mention)` | `await kbel.alink(mention)` |
| `kbel.resolve_coreference(text)` | `await kbel.aresolve_coreference(text)` |
| `for t in kbel.extract(text)` | `async for t in kbel.aextract(text)` |
| `for x in kbel.extract_and_link(text)` | `async for x in kbel.aextract_and_link(text)` |
| `for m, links in kbel.link_many(mentions)` | `async for m, links in kbel.alink_many(mentions)` |
| `for s in kbel.construct(text)` | `async for s in kbel.aconstruct(text)` |
| `for t in extractor.extract(text)` / `extract_batch(texts)` | `async for t in extractor.aextract(text)` / `aextract_batch(texts)` |
| `disambiguator.disambiguate(mention, candidates)` | `await disambiguator.adisambiguate(mention, candidates)` |

```python
import asyncio

async def link_all(mentions):
    return await asyncio.gather(*(kbel.alink(m, limit=1) for m in mentions))
```
