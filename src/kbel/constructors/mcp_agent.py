# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any, Optional

from kif_lib import Statement

from .llm import LLMConstructor, StatementList, StatementSpec, VOCABULARIES, to_statement

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool

LOG = logging.getLogger(__name__)

WIKIDATA_MCP_URL = 'https://wd-mcp.wmcloud.org/mcp/'
WIKIDATA_ENTITY = 'http://www.wikidata.org/entity/'
SEARCH_TOOLS = ('search_items', 'search_properties')

SYSTEM_PROMPT = """You build knowledge graph statements from a text, in the vocabulary of \
{vocabulary}. {convention}

You have tools that query the knowledge base. Work like this:
1. List the facts the text states.
2. In a single turn, search the identifiers of all the entities and properties they need. \
Never use an identifier from memory: use only identifiers returned by a tool.
3. Search again only for what was not found or is ambiguous.
4. Answer with the statements.
Your job is to translate the text, not to check it: do not look up whether the knowledge \
base already states, or agrees with, a fact.

Rules for the statements:
- "subject" and "property" are full IRIs; "snak" is "value", "some_value" (the value is \
unknown) or "no_value" (there is none).
- A value has a "type" (item, iri, string, text, external_id, time or quantity) and a \
"value": the full IRI for an item, an ISO 8601 date as precise as the text for time, a \
number for quantity (with the "unit" entity IRI when it has one).
- State only what the text says. Leave out a fact whose identifiers you cannot find.
- Be economical: do not repeat searches and stop as soon as you can answer.{instructions}"""

_WIKIDATA_ID = re.compile(r'\b[QP][1-9]\d*\b')
_BARE_ID = re.compile(r'^(?:(?:wd|wdt):)?([QP][1-9]\d*)$')


def _expand(iri: str | None) -> str | None:
    """A bare Wikidata id (``Q42``, ``wd:Q42``) as its entity IRI; anything else unchanged."""
    match = _BARE_ID.match((iri or '').strip())
    return WIKIDATA_ENTITY + match[1] if match else iri


def _expand_ids(spec: StatementSpec) -> StatementSpec:
    value = spec.value
    if value is not None:
        changes = {'unit': _expand(value.unit)}
        if value.type == 'item':
            changes['value'] = _expand(value.value)
        value = value.model_copy(update=changes)
    return spec.model_copy(update={
        'subject': _expand(spec.subject), 'property': _expand(spec.property), 'value': value})


def _used_ids(spec: StatementSpec) -> set[str]:
    iris = [spec.subject, spec.property]
    if spec.snak == 'value' and spec.value is not None:
        iris.append(spec.value.unit)
        if spec.value.type == 'item':
            iris.append(spec.value.value)
    return {iri.removeprefix(WIKIDATA_ENTITY) for iri in iris
            if iri and iri.startswith(WIKIDATA_ENTITY)}


class MCPAgentConstructor(LLMConstructor, strategy_name='mcp-agent'):
    """Builds statements with an LLM agent that queries a knowledge base through MCP.

    For each window of text (see the ``llm`` constructor) a LangChain agent reads
    it, looks up entities and properties with the tools of an MCP server
    (by default the Wikidata MCP of Wikimedia Deutschland) and answers
    with the statements, in the same schema as the ``llm`` constructor.
    KBEL's search and disambiguation are not used.

    With `grounded` (the default), a statement that uses a Wikidata id
    that no tool returned is dropped, so ids written from memory do not
    get through.

    Windows are smaller than in ``llm`` (300 words): an agent resends its
    search results at every step.

    After a run, `traces` has one entry per unit: ``unit``, ``context``, ``messages``
    (the agent's conversation, tool calls included), ``statements`` and
    ``dropped`` (the answers left out).

    Requires ``pip install 'kbel[mcp]'`` and a model that calls tools.

    Example:
        >>> constructor = Constructor('mcp-agent', model=chat_model)
        >>> kbel = KBEL('wikidata', constructor=constructor)
        >>> list(kbel.construct('Marie Curie was born in Warsaw.'))

    Args (besides those of the ``llm`` constructor):
        mcp_url: URL of a streamable HTTP MCP server.
        connections: Servers in the format of `MultiServerMCPClient`
            (instead of `mcp_url`).
        tools: LangChain tools to use instead of connecting to a server.
        tool_names: Keep only these tools, or ``'all'``. By default the
            default server is limited to item and property search: its other
            tools (statements, class hierarchy, SPARQL) return large answers
            that cost many tokens. Other servers keep all their tools.
        max_steps: Graph steps the agent may take per unit; a unit that
            needs more gives no statements.
        grounded: Drop statements with Wikidata ids that no tool returned.
        max_concurrency: Units processed at once (default 2, the public
            server is shared).
    """

    max_unit_words: int | None = 300

    def __init__(
        self,
        strategy_name: str,
        model: Any = None,
        *args: Any,
        mcp_url: str = WIKIDATA_MCP_URL,
        connections: dict[str, Any] | None = None,
        tools: Optional[Sequence['BaseTool']] = None,
        tool_names: Sequence[str] | str | None = None,
        max_steps: int = 25,
        grounded: bool = True,
        max_concurrency: int = 2,
        **kwargs: Any,
    ):
        super().__init__(
            strategy_name, model, *args, max_concurrency=max_concurrency, **kwargs)
        if max_steps < 1:
            raise ValueError('max_steps must be a positive integer.')
        self.connections = connections or {
            'wikidata': {'transport': 'streamable_http', 'url': mcp_url}}
        default_server = tools is None and not connections and mcp_url == WIKIDATA_MCP_URL
        if tool_names is None and default_server:
            tool_names = SEARCH_TOOLS
        self.tool_names = None if tool_names in (None, 'all') else list(tool_names)
        self.max_steps = max_steps
        self.grounded = grounded
        self.traces: list[dict[str, Any]] = []
        self._tools = list(tools) if tools is not None else None

    async def atools(self) -> list['BaseTool']:
        """The tools given to the agent (loaded from the MCP server once)."""
        if self._tools is None:
            try:
                from langchain_mcp_adapters.client import MultiServerMCPClient
            except ModuleNotFoundError as e:
                raise ImportError(
                    "The mcp-agent constructor needs the MCP adapters:\n\n"
                    "    pip install 'kbel[mcp]'") from e
            self._tools = await MultiServerMCPClient(self.connections).get_tools()
        if self.tool_names is None:
            return self._tools
        missing = set(self.tool_names) - {t.name for t in self._tools}
        if missing:
            raise ValueError(f'Unknown tools: {", ".join(sorted(missing))}')
        return [t for t in self._tools if t.name in self.tool_names]

    def _system_prompt(self) -> str:
        name = self.vocabulary or (
            self._vocabulary_name()
            if getattr(self.kbel, '_knowledge_base', None) is not None else 'Wikidata')
        known = next((v for k, v in VOCABULARIES.items() if name.lower().startswith(k)), None)
        return SYSTEM_PROMPT.format(
            vocabulary=known[0] if known else name,
            convention=(f'In {known[0]}, {known[1]}.' if known else
                        f'Identify every entity and property by its full IRI in {name}.'),
            instructions=f'\n- {self.instructions}' if self.instructions else '')

    async def _processor(self) -> Callable[[str, str | None], Awaitable[list[Statement]]]:
        from langchain.agents import create_agent
        from langchain.agents.structured_output import ToolStrategy
        from langgraph.errors import GraphRecursionError

        agent = create_agent(
            self.model, await self.atools(), system_prompt=self._system_prompt(),
            response_format=ToolStrategy(StatementList))
        self.traces = []

        async def process(unit: str, context: str | None = None) -> list[Statement]:
            trace: dict[str, Any] = {
                'unit': unit, 'context': context, 'messages': [], 'statements': [],
                'dropped': []}
            self.traces.append(trace)
            answer = None
            try:
                async for state in agent.astream(
                        {'messages': [
                            ('user', f'{self._context_prompt(context)}Text:\n{unit}')]},
                        config={'recursion_limit': self.max_steps}, stream_mode='values'):
                    trace['messages'] = state['messages']
                    answer = state.get('structured_response', answer)
            except GraphRecursionError:
                LOG.warning(f'The agent did not finish in {self.max_steps} steps: {unit[:80]!r}')
            if answer is None:
                return []
            seen = {i for m in trace['messages'] if m.type == 'tool' and m.name != 'StatementList'
                    for i in _WIKIDATA_ID.findall(str(m.content))}
            for spec in answer.statements:
                spec = _expand_ids(spec)
                statement = to_statement(spec, self.iri_prefixes)
                if statement is None or (self.grounded and not _used_ids(spec) <= seen):
                    trace['dropped'].append(spec)
                    LOG.debug(f'Dropped statement {spec}')
                else:
                    trace['statements'].append(statement)
            return trace['statements']

        return process
