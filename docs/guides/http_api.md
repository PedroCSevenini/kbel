# HTTP API

KBEL can also run as a service, so that other applications use it over HTTP
(the `api` extra, built with FastAPI). It can run on a machine of its own,
the one with the GPU and the local models.

```bash
pip install "kbel[api,llm] @ git+https://github.com/lapic-ufjf/kbel.git"
kbel-api                     # http://127.0.0.1:8000/docs (Swagger)
```

or with Docker (keys and settings in `.env`, see [`.env.example`](./.env.example)):

```bash
docker compose up --build    # http://localhost:8000/docs
```

| Route | |
|-------|---|
| `GET /extractors`, `/disambiguators`, `/coreference-resolvers`, `/knowledge-bases`, `/constructors` | The components available, with the extra each one needs and whether it is installed. |
| `GET /<kind>/<name>` | The options of a component (from its constructor). |
| `POST /pipelines` | Configure a pipeline (knowledge base, disambiguator, extractor, coreference resolver, or a constructor); its models are loaded once. Also `GET /pipelines`, `GET` and `DELETE /pipelines/<id>`. |
| `POST /extract` | Text → triples, by sentence or paragraph (`unit`). |
| `POST /construct` | Text → KIF statements, as JSON or, with `?format=turtle` / `ntriples`, RDF. With a constructor in the pipeline, the constructor builds them. |
| `POST /coreference` | Text → text with its coreferences resolved. |
| `POST /search` | Term → candidates of the knowledge base. |
| `POST /link` | Mentions → ranked entities (disambiguation). |
| `POST /link-triples` | Triples extracted elsewhere (each with its sentence and context) → the links of subject, predicate and object, the object by the predicate's datatype, plus the candidates of each part. |

The steps take `pipeline_id`, or the configuration itself as `pipeline`, or
neither (the server default: `wikidata` and `naive`). `/extract`,
`/construct` and `/link` stream NDJSON with `?stream=true`. The Swagger page
lists ready-to-run bodies for each route (menu *Examples*).

```bash
curl -X POST localhost:8000/pipelines -H 'Content-Type: application/json' -d '{
  "knowledge_base": "wikidata",
  "disambiguator": "naive",
  "extractor": {"name": "llm", "options": {
    "model_name": "openai/gpt-4o-mini", "model_provider": "openai",
    "model_endpoint": "https://openrouter.ai/api/v1",
    "model_apikey": "${OPENROUTER_API_KEY}"}}}'
# {"id": "3f1c…", ...}

curl -X POST localhost:8000/construct -H 'Content-Type: application/json' \
     -d '{"pipeline_id": "3f1c…", "text": "Alan Turing was born in London."}'
```

A `"${VAR}"` option is read from the server's environment, so keys stay on
the server; secrets in the options are masked in the answers. Equal
configurations share one pipeline, and at most `KBEL_API_MAX_PIPELINES`
(default 8) stay loaded: the least recently used one is closed to make
room.

| Variable | Default | |
|----------|---------|---|
| `KBEL_API_HOST`, `KBEL_API_PORT` | `127.0.0.1`, `8000` | Where to listen (`0.0.0.0` in Docker). |
| `KBEL_API_MAX_PIPELINES` | `8` | Pipelines kept loaded. |
| `KBEL_API_DEFAULT_PIPELINE` | `{"knowledge_base": "wikidata", "disambiguator": "naive"}` | Pipeline of requests that name none (JSON). |
| `KBEL_API_CORS_ORIGINS` | none | Browser origins allowed, comma separated. |
| `KBEL_API_LOG_LEVEL` | `info` | |

The Docker image installs the extras of the `KBEL_EXTRAS` build argument
(default `api,llm`); `INSTALL_JAVA=true` adds Java for `openie`, and
`PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu` keeps PyTorch
CPU-only. Downloaded models are kept in the `kbel-data` volume. ReLiK and the
`spacy` and `maverick` coreference resolvers need a Python 3.10 or 3.11
interpreter, which the image does not include.

