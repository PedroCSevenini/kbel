# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""Request and response models of the API."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from kbel.core.mention import EntityType, Mention

# -- configuration -------------------------------------------------------------


class Component(BaseModel):
    """A plugin chosen by name, with the options of its constructor."""

    model_config = ConfigDict(extra='forbid')

    name: str = Field(min_length=1, description='Name of the plugin, as listed by the API.')
    options: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            'Constructor options of the plugin (see its entry in the listing). A string of '
            'the form "${VAR}" is replaced by the environment variable VAR of the server, '
            'so API keys do not need to travel in requests.'),
    )


class PipelineConfig(BaseModel):
    """What a pipeline is made of. A component can also be given by name only."""

    model_config = ConfigDict(
        extra='forbid',
        json_schema_extra={'examples': [{
            'knowledge_base': 'wikidata',
            'disambiguator': 'naive',
            'extractor': {
                'name': 'llm',
                'options': {
                    'model_name': 'google/gemini-2.5-flash',
                    'model_provider': 'openai',
                    'model_endpoint': 'https://openrouter.ai/api/v1',
                    'model_apikey': '${OPENROUTER_API_KEY}',
                },
            },
            'coreference': None,
            'search_limit': 10,
        }]},
    )

    knowledge_base: Component = Field(
        default_factory=lambda: Component(name='wikidata'),
        description='Where candidates are searched (see GET /knowledge-bases).')
    disambiguator: Component | None = Field(
        None, description='Ranks the candidates (see GET /disambiguators).')
    extractor: Component | None = Field(
        None, description='Extracts triples from text (see GET /extractors).')
    coreference: Component | None = Field(
        None, description='Resolves coreferences first (see GET /coreference-resolvers).')
    constructor: Component | None = Field(
        None, description='An end-to-end solution that builds the statements of /construct '
                          'by itself, instead of the extractor, search and disambiguator '
                          '(see GET /constructors).')
    search_limit: int = Field(10, ge=1, le=100, description='Candidates retrieved per mention.')

    @field_validator('knowledge_base', 'disambiguator', 'extractor', 'coreference', 'constructor',
                     mode='before')
    @classmethod
    def _by_name(cls, value: Any) -> Any:
        return {'name': value} if isinstance(value, str) else value


class PipelineInfo(BaseModel):
    """A pipeline loaded on the server. Secrets in its options are masked."""

    id: str = Field(description='Derived from the configuration: the same configuration '
                                'always gets the same id.')
    config: PipelineConfig
    created_at: datetime
    last_used_at: datetime


# -- components ----------------------------------------------------------------


class Parameter(BaseModel):
    """An option of a plugin's constructor."""

    name: str
    type: str | None = Field(None, description='Python type annotation, when there is one.')
    required: bool
    default: Any = None
    choices: list[Any] | None = Field(None, description='Accepted values, when they are fixed.')


class ComponentSummary(BaseModel):
    """A plugin that can be used in a pipeline."""

    name: str
    description: str | None = None
    extra: str | None = Field(
        None, description='KBEL extra that installs its dependencies (pip install "kbel[extra]").')
    available: bool = Field(description='Whether its known dependencies are installed.')
    missing: list[str] = Field(default_factory=list, description='Dependencies not found.')
    error: str | None = Field(None, description='Why the plugin could not be loaded, if it could not.')


class ComponentDetail(ComponentSummary):
    """A plugin and the options it accepts."""

    parameters: list[Parameter] = Field(
        default_factory=list,
        description='Options that can be given in "options". Options that only make sense '
                    'in Python (already loaded models, server handles) are left out.')


# -- execution -----------------------------------------------------------------


class PipelineSelector(BaseModel):
    """Which pipeline runs the request."""

    pipeline_id: str | None = Field(None, description='A pipeline created with POST /pipelines.')
    pipeline: PipelineConfig | None = Field(
        None, description='An inline configuration, loaded once and reused by later requests '
                          'with the same configuration. With neither field, the server default '
                          'pipeline runs the request.')

    @model_validator(mode='after')
    def _one_pipeline(self) -> 'PipelineSelector':
        if self.pipeline_id is not None and self.pipeline is not None:
            raise ValueError('Give either "pipeline_id" or "pipeline", not both.')
        return self


Unit = Literal['sentence', 'paragraph']
UNIT = Field(None, description='What the extractor gets at a time. Defaults to the '
                               "extractor's own unit: sentences for models trained on "
                               'sentences, paragraphs for LLMs (fewer calls, more context).')


class ExtractRequest(PipelineSelector):
    text: str = Field(min_length=1, description='Input text; paragraphs are separated by blank lines.')
    prompt: str | None = Field(None, description='Prompt for LLM extractors (replaces the default).')
    unit: Unit | None = UNIT
    max_concurrency: int = Field(8, ge=1, le=64)


class ConstructRequest(PipelineSelector):
    text: str = Field(min_length=1, description='Input text; paragraphs are separated by blank lines.')
    language: str | None = Field(None, description='Language code of the text, e.g. "en" or "pt".')
    search_limit: int | None = Field(None, ge=1, le=100,
                                     description="Defaults to the pipeline's search_limit.")
    unit: Unit | None = UNIT
    max_concurrency: int = Field(8, ge=1, le=64)


class CoreferenceRequest(PipelineSelector):
    text: str = Field(min_length=1)


class SearchRequest(PipelineSelector):
    term: str = Field(min_length=1, description='What to search for.')
    entity_type: EntityType = Field(EntityType.ITEM, description='Search items or properties.')
    language: str | None = Field(None, description='Language of labels and descriptions (default "en").')
    limit: int | None = Field(None, ge=1, le=100,
                              description="Defaults to the pipeline's search_limit.")


class MentionIn(BaseModel):
    """A term to link, with the sentence and context it appears in."""

    term: str = Field(min_length=1)
    text: str | None = Field(None, description='The sentence of the term (defaults to the term).')
    context: str | None = Field(None, description='A wider context, e.g. the paragraph.')
    entity_type: EntityType = EntityType.ITEM
    language: str | None = None

    def to_mention(self) -> Mention:
        return Mention(term=self.term, text=self.text or self.term, context=self.context,
                       entity_type=self.entity_type, language=self.language)


class LinkRequest(PipelineSelector):
    mentions: list[MentionIn] = Field(min_length=1, max_length=500)
    search_limit: int | None = Field(None, ge=1, le=100,
                                     description="Defaults to the pipeline's search_limit.")
    limit: int = Field(10, ge=1, le=100, description='Ranked links returned per mention.')
    max_concurrency: int = Field(8, ge=1, le=64)


class TripleIn(BaseModel):
    """A triple extracted elsewhere, with the sentence and context it comes from."""

    subject: str = Field(min_length=1)
    predicate: str = Field(min_length=1)
    object: str = Field(min_length=1)
    text: str | None = Field(None, description='The sentence of the triple (defaults to the '
                                               'triple itself).')
    context: str | None = Field(None, description='A wider context, e.g. the paragraph.')


class LinkTriplesRequest(PipelineSelector):
    triples: list[TripleIn] = Field(min_length=1, max_length=500)
    language: str | None = Field(None, description='Language of the text, e.g. "pt": it decides '
                                                   'how dates and numbers are read.')
    search_limit: int | None = Field(None, ge=1, le=100,
                                     description="Defaults to the pipeline's search_limit.")
    limit: int = Field(10, ge=1, le=100, description='Ranked links returned per part.')
    max_concurrency: int = Field(8, ge=1, le=64)
    candidates: bool = Field(True, description='Also return the search results of each part '
                                               '(what a reviewer can choose from).')


# -- results -------------------------------------------------------------------

#: A KIF value as JSON: ``{"type": "item", "iri": ...}``,
#: ``{"type": "property", "iri": ..., "datatype": "time"}``,
#: ``{"type": "time", "value": "1912-06-23T00:00:00+00:00", "precision": "day"}``,
#: ``{"type": "quantity", "amount": "5", "unit": ...}``,
#: ``{"type": "string" | "text" | "external_id", "value": ..., "language": ...}``.
Value = dict[str, Any]


class TripleOut(BaseModel):
    subject: str
    predicate: str
    object: str


class ExtractResponse(BaseModel):
    pipeline_id: str
    triples: list[TripleOut]


class StatementOut(BaseModel):
    subject: Value
    property: Value
    snak: Literal['value', 'some_value', 'no_value'] = Field(
        description='"value", or that the value is unknown ("some_value") or does not exist '
                    '("no_value").')
    value: Value | None = None
    kif: dict[str, Any] = Field(description='The statement in KIF JSON (KIF_Object.from_json).')


class ConstructResponse(BaseModel):
    pipeline_id: str
    statements: list[StatementOut]


class CoreferenceResponse(BaseModel):
    pipeline_id: str
    text: str
    resolved_text: str
    changed: bool


class CandidateOut(BaseModel):
    iri: str
    id: str | None = None
    label: str
    description: str | None = None
    aliases: list[str] = Field(default_factory=list)
    datatype: str | None = Field(None, description='For a property, the datatype of its values.')


class SearchResponse(BaseModel):
    pipeline_id: str
    candidates: list[CandidateOut]


class LinkOut(BaseModel):
    entity: Value
    candidate: CandidateOut | None = None
    score: float | None = None
    is_literal: bool


class MentionLinks(BaseModel):
    mention: MentionIn
    links: list[LinkOut]


class LinkResponse(BaseModel):
    pipeline_id: str
    results: list[MentionLinks]


class PartLinks(BaseModel):
    links: list[LinkOut]
    candidates: list[CandidateOut] = Field(
        default_factory=list, description='Search results (with "candidates": true).')


class TripleLinks(BaseModel):
    triple: TripleOut
    subject: PartLinks
    predicate: PartLinks
    object: PartLinks
    snak: Literal['value', 'some_value', 'no_value'] = Field(
        'value', description='"some_value" / "no_value" when the object says that the value is '
                             'unknown / does not exist (then the object has no links).')


class LinkTriplesResponse(BaseModel):
    pipeline_id: str
    results: list[TripleLinks]


class Health(BaseModel):
    status: Literal['ok']
    version: str
    pipelines: int = Field(description='Pipelines currently loaded.')
