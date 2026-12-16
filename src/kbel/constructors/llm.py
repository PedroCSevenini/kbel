# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any, Literal, Optional

from kif_lib import (
    IRI,
    ExternalId,
    Item,
    NoValueSnak,
    Property,
    Quantity,
    SomeValueSnak,
    Statement,
    String,
    Text,
    ValueSnak,
)
from pydantic import BaseModel, Field

from kbel.core.text import split_paragraphs, split_sentences
from kbel.core.values import parse_time

from .abc import Constructor

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

LOG = logging.getLogger(__name__)

VOCABULARIES: dict[str, tuple[str, str]] = {
    'wikidata': (
        'Wikidata',
        'items are http://www.wikidata.org/entity/Q... (Marie Curie is '
        'http://www.wikidata.org/entity/Q7186) and properties '
        'http://www.wikidata.org/entity/P... (place of birth is '
        'http://www.wikidata.org/entity/P19)'),
    'dbpedia': (
        'DBpedia',
        'resources are http://dbpedia.org/resource/... (Marie Curie is '
        'http://dbpedia.org/resource/Marie_Curie) and properties '
        'http://dbpedia.org/ontology/... (birth place is '
        'http://dbpedia.org/ontology/birthPlace)'),
}

SYSTEM_PROMPT = """You build knowledge graph statements from a text, using only your own \
knowledge of {vocabulary}. {convention}

Each statement has:
- "subject": the full IRI of the entity the statement is about;
- "property": the full IRI of the property that expresses the relation;
- "snak": "value" (the default), "some_value" (the property applies but the value is \
unknown) or "no_value" (the property is known not to apply);
- "value", for snak "value": an object with a "type" and a "value":
  - "item": the full IRI of an entity;
  - "iri": an IRI that is a plain link, not an entity;
  - "string": a string; "text": a text, with its "language" code; "external_id": an \
identifier;
  - "time": a date as ISO 8601, as precise as the text is (1867-11-07, 1867-11 or 1867);
  - "quantity": a number, with "unit" set to the full IRI of the unit entity when it has one.

Rules:
- Use only identifiers that you are sure exist in {vocabulary}. Leave out any fact whose \
subject, property or entity value you cannot identify with certainty. Never invent an \
identifier.
- State only what the text says; do not add outside facts.
- Resolve pronouns and other references to the entity they mean.
- Give each fact once.{instructions}

{format_instructions}"""

HUMAN_PROMPT = '{context}Text:\n{text}'

CONTEXT_PROMPT = (
    'Context (what comes right before the text, processed separately: use it only to resolve '
    'references and to complete facts that the text states):\n{context}\n\n')


def sliding_windows(
    text: str, max_words: int, overlap: int = 2,
) -> list[tuple[str | None, str]]:
    """(context, window) pairs covering `text` with as few windows as possible.

    Each window is filled with whole sentences, across paragraphs, up to
    `max_words` words (a longer sentence is cut between words). Windows do
    not repeat each other: the context of a window is the last `overlap`
    sentences before it (at most ``max_words // 4`` words), None for the
    first one.
    """
    sentences: list[tuple[int, str]] = []
    for number, paragraph in enumerate(split_paragraphs(text)):
        for sentence in split_sentences(paragraph):
            words = sentence.split()
            if len(words) <= max_words:
                sentences.append((number, sentence))
            else:
                sentences.extend(
                    (number, ' '.join(words[i:i + max_words]))
                    for i in range(0, len(words), max_words))

    def join(items: list[tuple[int, str]]) -> str:
        out = ''
        for i, (number, sentence) in enumerate(items):
            if i:
                out += ' ' if number == items[i - 1][0] else '\n\n'
            out += sentence
        return out

    bounds: list[tuple[int, int]] = []
    start = size = 0
    for i, (_, sentence) in enumerate(sentences):
        length = len(sentence.split())
        if i > start and size + length > max_words:
            bounds.append((start, i))
            start, size = i, 0
        size += length
    if sentences:
        bounds.append((start, len(sentences)))

    windows = []
    for start, end in bounds:
        context = join(sentences[max(0, start - overlap):start])
        limit = max_words // 4
        tail = context.split()
        if len(tail) > limit:
            context = ' '.join(tail[len(tail) - limit:])
        windows.append((context or None, join(sentences[start:end])))
    return windows


class ValueSpec(BaseModel):
    """The value of a statement."""

    type: Literal['item', 'iri', 'string', 'text', 'external_id', 'time', 'quantity'] = Field(
        description='What kind of value it is.')
    value: str = Field(
        description='An entity IRI (item), a link (iri), the string, text or identifier, '
                    'an ISO 8601 date (time) or a number (quantity).')
    language: Optional[str] = Field(None, description='Language code of a text value.')
    unit: Optional[str] = Field(None, description='Full IRI of the unit entity of a quantity.')


class StatementSpec(BaseModel):
    """A KIF statement: ``Statement(Item(subject), snak)``."""

    subject: str = Field(description='Full IRI of the subject entity.')
    property: str = Field(description='Full IRI of the property.')
    snak: Literal['value', 'some_value', 'no_value'] = Field(
        'value', description='A value snak, or a some-value / no-value snak.')
    value: Optional[ValueSpec] = Field(None, description='The value; only for snak "value".')


class StatementList(BaseModel):
    """What the model answers: the statements of a text."""

    statements: list[StatementSpec] = Field(default_factory=list)


_IRI = re.compile(r'^[A-Za-z][A-Za-z0-9+.-]*://[^\s<>"{}|\\^`]+$')


def _iri(text: str | None, prefixes: Sequence[str] | None = None) -> str | None:
    value = (text or '').strip().strip('<>')
    if not _IRI.match(value):
        return None
    if prefixes and not value.startswith(tuple(prefixes)):
        return None
    return value


def _value(spec: ValueSpec, prefixes: Sequence[str] | None) -> Any:
    kind, text = spec.type, spec.value.strip()
    if not text:
        return None
    if kind == 'item':
        iri = _iri(text, prefixes)
        return Item(iri) if iri else None
    if kind == 'iri':
        iri = _iri(text)
        return IRI(iri) if iri else None
    if kind == 'string':
        return String(text)
    if kind == 'text':
        return Text(text, spec.language or 'en')
    if kind == 'external_id':
        return ExternalId(text)
    if kind == 'time':
        return parse_time(text)
    try:
        amount = Decimal(text.replace(',', ''))
    except InvalidOperation:
        return None
    if spec.unit:
        unit = _iri(spec.unit, prefixes)
        return Quantity(amount, Item(unit)) if unit else None
    return Quantity(amount)


def to_statement(spec: StatementSpec, prefixes: Sequence[str] | None = None) -> Statement | None:
    """The KIF `Statement` of a model's answer, or None if it is not a valid one.

    A statement is dropped when an IRI is malformed (or, with `prefixes`,
    outside the vocabulary), a value cannot be built (an unreadable date or
    number) or a value is missing for a value snak.
    """
    subject, predicate = _iri(spec.subject, prefixes), _iri(spec.property, prefixes)
    if subject is None or predicate is None:
        return None
    try:
        if spec.snak == 'some_value':
            return Statement(Item(subject), SomeValueSnak(Property(predicate)))
        if spec.snak == 'no_value':
            return Statement(Item(subject), NoValueSnak(Property(predicate)))
        value = _value(spec.value, prefixes) if spec.value is not None else None
        if value is None:
            return None
        return Statement(Item(subject), ValueSnak(Property(predicate), value))
    except (TypeError, ValueError) as e:
        LOG.debug(f'Not a valid statement {spec}: {e}')
        return None


class LLMConstructor(Constructor, strategy_name='llm'):
    """Builds statements from a text with an LLM alone, in the vocabulary of a base.

    One prompt per window of text (see `unit`): the model reads
    the text and writes the statements, identifying entities and
    properties by their IRIs in the chosen vocabulary (Wikidata, DBpedia,
    ...) from its own knowledge. There is no search and no disambiguation:
    nothing but the model is involved, so it is the cheapest way to build
    statements and as good as the model's memory of the vocabulary.

    The answer is parsed with a LangChain `PydanticOutputParser` whose
    schema mirrors KIF's `Statement` (subject, property, a value, some-value
    or no-value snak; values of type item, IRI, string, text, external id,
    time and quantity). It is converted to KIF statements, and an answer
    that is not valid (malformed IRI, unreadable date or number, missing
    value) is dropped. Units are processed concurrently and each one's
    statements are yielded, in text order, as soon as it is done.

    A knowledge base is not needed (``KBEL(Constructor('llm', ...))``);
    if the `KBEL` has one, its search plugin's name is the default
    `vocabulary` (``'wikidata-vdb'`` is Wikidata) and nothing else of it is
    used.

    Example:
        >>> from langchain_openai import ChatOpenAI
        >>> constructor = Constructor(
        ...     'llm', model=ChatOpenAI(model='gpt-4o'), vocabulary='Wikidata')
        >>> kbel = KBEL(constructor=constructor)
        >>> for statement in kbel.construct('Marie Curie was born in Warsaw.'):
        ...     print(statement)

    Args:
        strategy_name: Name of this strategy.
        model: A LangChain chat model; or give `model_name`,
            `model_provider`, `model_endpoint`, `model_apikey` and
            `model_params` to have one built (as the ``llm`` extractor).
        vocabulary: The vocabulary of the statements: ``'wikidata'`` and
            ``'dbpedia'`` are known (the prompt then shows how their IRIs
            look); any other name is used as given, together with
            `instructions` on its IRIs.
        iri_prefixes: If given, entities and properties must have an IRI
            that starts with one of these (e.g. ``['http://www.wikidata.org/']``);
            other statements are dropped.
        unit: What is processed at a time. ``'window'`` (default) packs the
            text into as few windows of at most `max_unit_words` words as
            possible, so a short text is a single call; ``'paragraph'`` and
            ``'sentence'`` make one call per paragraph or sentence.
        max_unit_words: Size limit of a window or paragraph (750 by default).
        overlap: With windows, how many sentences before each window are
            given as context, to resolve references across the cut.
        max_concurrency: Units processed at once.
        instructions: Extra guidance appended to the prompt (domain, how
            the vocabulary's IRIs look, relations of interest...).
    """

    unit = 'window'
    max_unit_words: int | None = 750

    def __init__(
        self,
        strategy_name: str,
        model: Optional['BaseChatModel'] = None,
        model_name: str | None = None,
        model_provider: Optional[Literal['ibm', 'openai', 'ollama']] = None,
        model_params: dict[str, Any] | None = None,
        model_apikey: str | None = None,
        model_endpoint: str | None = None,
        vocabulary: str | None = None,
        iri_prefixes: Sequence[str] | None = None,
        unit: str | None = None,
        max_unit_words: int | None = None,
        max_concurrency: int = 8,
        instructions: str | None = None,
        overlap: int = 2,
    ):
        super().__init__()
        try:
            import langchain_core  # noqa: F401
        except ModuleNotFoundError as e:
            raise ImportError(
                "LLM support is not available because the optional dependencies are not installed.\n\n"
                "Install them with:\n\n"
                "    pip install 'kbel[llm]'"
            ) from e
        if max_concurrency < 1:
            raise ValueError('max_concurrency must be a positive integer.')
        if unit not in (None, 'window', 'paragraph', 'sentence'):
            raise ValueError("unit must be 'window', 'paragraph' or 'sentence'.")
        if max_unit_words is not None and max_unit_words < 1:
            raise ValueError('max_unit_words must be a positive integer.')
        if overlap < 0:
            raise ValueError('overlap must not be negative.')
        if model is None:
            from kbel.disambiguators.llm.utils import build_model
            model = build_model(
                model_name=model_name, provider=model_provider, endpoint=model_endpoint,
                apikey=model_apikey, **(model_params or {}))
        self._model = model
        self.vocabulary = vocabulary
        self.iri_prefixes = list(iri_prefixes) if iri_prefixes else None
        self.max_concurrency = max_concurrency
        self.instructions = instructions
        self.overlap = overlap
        if unit is not None:
            self.unit = unit
        if max_unit_words is not None:
            self.max_unit_words = max_unit_words

    @property
    def model(self) -> 'BaseChatModel':
        return self._model

    def _vocabulary_name(self) -> str:
        if self.vocabulary:
            return self.vocabulary
        base = getattr(self.kbel, '_knowledge_base', None) if self.kbel is not None else None
        if base is None:
            raise ValueError(
                'The llm constructor needs a `vocabulary` (e.g. "Wikidata"), or a KBEL with a '
                'knowledge base to take it from.')
        return getattr(base, 'search_name', None) or type(base).__name__

    def chain(self):
        """The LangChain chain: prompt | model | `PydanticOutputParser` of `StatementList`."""
        from langchain_core.output_parsers import PydanticOutputParser
        from langchain_core.prompts import ChatPromptTemplate

        name = self._vocabulary_name()
        known = next((v for k, v in VOCABULARIES.items() if name.lower().startswith(k)), None)
        parser = PydanticOutputParser(pydantic_object=StatementList)
        prompt = ChatPromptTemplate.from_messages(
            [('system', SYSTEM_PROMPT), ('human', HUMAN_PROMPT)]).partial(
            vocabulary=known[0] if known else name,
            convention=(f'In {known[0]}, {known[1]}.' if known else
                        f'Identify every entity and property by its full IRI in {name}.'),
            instructions=f'\n- {self.instructions}' if self.instructions else '',
            context='',
            format_instructions=parser.get_format_instructions())
        return prompt | self._model | parser

    def _units(self, text: str) -> list[tuple[str | None, str]]:
        """(context, unit) pairs: the pieces of `text` processed one at a time."""
        if self.unit == 'window':
            return sliding_windows(text, self.max_unit_words, self.overlap)
        from kbel.core.kbel import KBEL

        return [(None, unit) for unit, _ in
                KBEL.units_of(text, self.unit, self.max_unit_words)]

    @staticmethod
    def _context_prompt(context: str | None) -> str:
        return CONTEXT_PROMPT.format(context=context) if context else ''

    async def _processor(self) -> Callable[[str, str | None], Awaitable[list[Statement]]]:
        """The function that turns one unit of text (and its context) into statements."""
        chain = self.chain()

        async def process(unit: str, context: str | None = None) -> list[Statement]:
            answer = await chain.ainvoke(
                {'text': unit, 'context': self._context_prompt(context)})
            return [s for s in (to_statement(spec, self.iri_prefixes)
                                for spec in answer.statements) if s is not None]

        return process

    async def _aconstruct(
        self, text: str, language: str | None = None,
    ) -> AsyncIterator[Statement]:
        process = await self._processor()
        slots = asyncio.Semaphore(self.max_concurrency)

        async def limited(context: str | None, unit: str) -> list[Statement]:
            async with slots:
                return await process(unit, context)

        tasks = [asyncio.ensure_future(limited(context, unit))
                 for context, unit in self._units(text)]
        seen: set[Statement] = set()
        try:
            for task in tasks:
                for statement in await task:
                    if statement not in seen:
                        seen.add(statement)
                        yield statement
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
