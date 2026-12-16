# Complete solutions

Some knowledge graph construction solutions do not go through the stages of
KBEL (extract, search, disambiguate): they take a text and produce the
statements themselves. A **constructor** plugin wraps one of them behind
`construct`, so it can be used and evaluated like the pipeline:

```python
from kbel import KBEL

kbel = KBEL('my-solution')                       # no knowledge base needed
for statement in kbel.construct(text):           # an iterator of KIF statements
    print(statement)

async for statement in kbel.aconstruct(text):    # and its async twin
    ...
```

A constructor is chosen by name like any plugin: `KBEL('my-solution')`,
`KBEL(constructor='my-solution')`, `KBEL(Constructor('my-solution', option=1))`
or `kbel.constructor = 'my-solution'`. (A name that is also a knowledge
base, such as `wikidata`, is read as the knowledge base.) With a
constructor set, `construct` and `aconstruct` return what it produces;
`extract`, `link` and the other methods still use the instance's own
stages if they are configured.

## `llm`: an LLM builds the statements by itself

KBEL ships two constructors, `llm` and `mcp-agent`. With `llm`, a LangChain chat model reads the text and
writes the statements in the vocabulary of a knowledge base (Wikidata,
DBpedia, ...) **from its own knowledge**. There is no candidate search and
no disambiguation: one prompt per window of text and nothing else, so it is the
cheapest way to get statements, and as accurate as the model's memory of
the vocabulary's identifiers.

```python
from langchain_openai import ChatOpenAI
from kbel import KBEL, Constructor

constructor = Constructor('llm', model=ChatOpenAI(model='gpt-4o'), vocabulary='Wikidata')
kbel = KBEL(constructor=constructor)                  # no knowledge base needed

for statement in kbel.construct('Marie Curie was born in Warsaw on 7 November 1867.'):
    print(statement)
# Statement(Item(.../Q7186), ValueSnak(Property(.../P19), Item(.../Q270)))
# Statement(Item(.../Q7186), ValueSnak(Property(.../P569), Time(1867-11-07)))

constructor = Constructor('llm', model=chat_model, vocabulary='DBpedia')   # DBpedia IRIs instead
```

Without a ready model, give `model_name`, `model_provider` (`openai`,
`ollama` or `ibm`), `model_endpoint`, `model_apikey` and `model_params`, as
for the `llm` extractor. The `wikidata` and `dbpedia` vocabularies are
known (the prompt shows how their IRIs look); for another one give its name
and describe its IRIs in `instructions`. If the `KBEL` has a knowledge
base, its search plugin's name is the default vocabulary
(`wikidata-vdb` is Wikidata), but the base is not queried.

The answer is parsed with LangChain's `PydanticOutputParser`, with a
schema that mirrors KIF's `Statement`: a `subject` and a `property` (full
IRIs) and either a `value` (of type `item`, `iri`, `string`, `text`,
`external_id`, `time` or `quantity`, with `language` for texts and `unit`
for quantities), a `some_value` or a `no_value` snak. `constructor.chain()`
returns the `prompt | model | parser` chain, and the schema classes
(`StatementList`, `StatementSpec`, `ValueSpec`) are in
`kbel.constructors.llm`. Answers that are not valid statements (a
malformed IRI, an unreadable date or number, a missing value) are dropped.
Long texts are split into **sliding windows**: whole sentences are packed,
across paragraphs, into as few windows of at most `max_unit_words` words as
possible, so a short text is a single call. Each window after the first also
receives the previous `overlap` sentences as context, to resolve references
such as "she" across the cut; only the window itself is processed. Windows
run concurrently and their statements are yielded, in order and without
repetitions, as soon as each one is done.

| Option | Default | Meaning |
|--------|---------|---------|
| `model` | | A LangChain chat model (or the `model_*` options). |
| `vocabulary` | the search plugin's name | `'wikidata'`, `'dbpedia'` or the name of another vocabulary. Required without a knowledge base. |
| `iri_prefixes` | | Statements whose entities or properties have other IRIs are dropped (e.g. `['http://www.wikidata.org/']`). |
| `unit` | `'window'` | What is processed at a time: `'window'` (fewest calls), `'paragraph'` or `'sentence'`. |
| `max_unit_words` | `750` | Size limit of a window or paragraph. |
| `overlap` | `2` | Sentences before a window given as context (at most a quarter of `max_unit_words` words). |
| `max_concurrency` | `8` | Windows processed at once. |
| `instructions` | | Extra guidance for the prompt (domain, relations of interest, IRI conventions). |

Because nothing checks the identifiers against the base, a model can
produce an IRI that does not exist; `iri_prefixes` only guards its shape.
When that matters, prefer the pipeline (extraction + search +
disambiguation), whose statements are always made of entities the base
returned. Evaluate it with `--constructor llm` (the `--llm-*` options
choose the model).

## `mcp-agent`: an agent looks the identifiers up

`mcp-agent` is a LangChain agent that reads each window, searches the
entities and properties it needs through an
[MCP](https://modelcontextprotocol.io) server (by default the
[Wikidata MCP](https://www.wikidata.org/wiki/Wikidata:MCP)) and then writes
the statements. KBEL's search and disambiguation are not used.

```bash
pip install "kbel[mcp] @ git+https://github.com/lapic-ufjf/kbel.git"
```

```python
kbel = KBEL('wikidata', constructor=Constructor('mcp-agent', model=chat_model))

for statement in kbel.construct('Marie Curie was born in Warsaw.'):
    print(statement)

kbel.constructor.traces     # per window: the agent's messages and what was dropped
```

The model must support tool calling. By default, statements with a Wikidata
id that no tool returned are dropped, so ids written from memory do not get
through. It is much more expensive than `llm`: on a two-sentence paragraph
with `openai/gpt-4.1`, one run took about 54,000 input tokens and 26 s,
against about 1,000 tokens and 3 s for `llm`. The text goes to the model
provider and the agent's search terms go to the MCP server.

It takes the options of `llm` (with `max_concurrency` defaulting to `2` and
`max_unit_words` to `300`, as an agent resends its search results at every
step) and:

| Option | Default | Meaning |
|--------|---------|---------|
| `mcp_url` | the Wikidata MCP | A streamable HTTP MCP server. |
| `connections` | | Servers in the format of `MultiServerMCPClient`, instead of `mcp_url`. |
| `tools` | | LangChain tools to use instead of connecting to a server. |
| `tool_names` | item and property search | Tools given to the agent, or `'all'` (statements, class hierarchy and SPARQL cost many more tokens). Other servers keep all their tools. |
| `max_steps` | `25` | Agent steps per window; one that needs more gives no statements. |
| `grounded` | `True` | Drop statements with Wikidata ids that no tool returned. |

To add your own solution, subclass `Constructor` and implement **one** of:

```python
from kbel import Constructor
from kif_lib import Item, Property, Statement, ValueSnak

class MySolution(Constructor, strategy_name='my-solution'):
    def __init__(self, strategy_name, endpoint='http://localhost:8000', **options):
        super().__init__()
        self.endpoint = endpoint

    def _construct(self, text, language=None):          # a sync generator ...
        for s, p, o in my_library.build_graph(text, self.endpoint):
            yield Statement(Item(s), ValueSnak(Property(p), Item(o)))

    async def _aconstruct(self, text, language=None):   # ... or an async generator
        async for s, p, o in my_client.stream(text):
            yield Statement(Item(s), ValueSnak(Property(p), Item(o)))
```

- `_construct` is consumed lazily: `construct` iterates it in the caller's
  thread and `aconstruct` pulls it from a worker thread, so the event loop
  is never blocked. Yield statements as soon as you have them: callers
  receive them as they are produced and can stop early.
- Statements are KIF statements: the value can be an item, a property or a
  literal (`Time`, `Quantity`, `String`, …), and the snak a `ValueSnak`,
  `SomeValueSnak` or `NoValueSnak`.
- `self.kbel` is the `KBEL` it is attached to, so a hybrid solution can
  reuse the instance's knowledge base, extractor or disambiguator
  (`self.kbel.link(mention)`, `self.kbel.extract(text)`).
- Plugins from your own package are available once the module is imported
  (`--plugin my_package.my_solution` in the evaluation scripts). Solutions
  shipped with KBEL are listed in `Constructor.builtin` and imported on
  first use.
- **Hybrid solutions.** A solution that extracts triples itself but leaves
  the alignment to KBEL can call `self.kbel.aconstruct_with(text, extract)`,
  where `extract(texts)` returns the triples of each text (one paragraph at
  a time, or sentences with `unit='sentence'`). The instance's knowledge
  base and disambiguator link them into statements exactly as `construct`
  does: datatypes, literals, some-value and no-value snaks.

Evaluate it like any configuration, with the same metrics, safety and
output:

```bash
python scripts/evaluate_docred.py run --limit 50 --plugin my_package.my_solution \
    --constructor my-solution -X endpoint=http://localhost:8000
```

A solution that is a single step has no per-stage traces (only the total
time); a hybrid one also records its extraction, search and disambiguation
calls, and the error diagnosis of its triples. `--kb` and `--disambiguator`
apply to hybrid solutions.
