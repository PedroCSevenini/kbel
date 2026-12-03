# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import importlib
import logging
import shutil
import subprocess
from abc import abstractmethod
from collections.abc import AsyncIterable, AsyncIterator, Iterable, Iterator
from pathlib import Path
from typing import Any, ClassVar, Final

from kif_lib import KIF_Object

from kbel.core.mention import EntityType, Mention
from kbel.core.triple import Triple

LOG = logging.getLogger(__name__)


class TripleExtractor:
    """Base class for triple extractors.

    Plugins are created by name, ``TripleExtractor('mrebel', ...)``. The
    ones shipped with KBEL (`builtin`) are imported on first use; a custom
    plugin is available once the module that defines it is imported.

    Subclasses implement `_extract`, which returns the triples of a text
    as a list or an iterator (a generator is welcome: triples reach the
    caller as soon as they are found). The async API (`aextract`,
    `aextract_batch`) runs `_extract` in worker threads by default, so it
    must be thread-safe; extractors with a natively async backend override
    `_aextract` (an async generator), and those that process several texts
    at once more efficiently (e.g. a batched model) override
    `_extract_batch` (a generator of one iterable of triples per text) and
    set `batch_size`.

    `unit` says what `KBEL` gives the extractor at a time: ``'sentence'``
    (the default, right for models trained on single sentences) or
    ``'paragraph'`` (right for LLMs: one call per paragraph instead of one
    per sentence costs fewer tokens and sees more context). With
    paragraphs, `max_unit_words` cuts the longer ones between sentences.
    Both are class attributes, so a subclass or an instance can change
    them, and `KBEL.construct(..., unit=...)` overrides them per call.

    Parameters:
        strategy_name (str): Name of the extraction strategy plugin.
        graph (bool): Default for rendering a graph image on `extract`.
        graph_path (str | Path): Default output path of the graph image
            (format taken from the extension: png, svg, pdf or dot).
    """

    strategy_name: ClassVar[str]
    registry: Final[dict[str, type['TripleExtractor']]] = {}
    builtin: Final[dict[str, str]] = {
        'openie': 'kbel.extractors.openie',
        'mrebel': 'kbel.extractors.mrebel',
        'relik': 'kbel.extractors.relik',
        'relik-cie': 'kbel.extractors.relik',
        'kggen': 'kbel.extractors.kggen',
        'kggen-cluster': 'kbel.extractors.kggen',
        'llm': 'kbel.extractors.llm',
        'wikontic': 'kbel.extractors.wikontic',
    }
    batch_size: int = 1
    unit: str = 'sentence'
    max_unit_words: int | None = None

    @classmethod
    def _register(cls, extractor: type['TripleExtractor'], strategy_name: str):
        extractor.strategy_name = strategy_name
        cls.registry[strategy_name] = extractor

    @classmethod
    def __init_subclass__(cls, strategy_name: str):
        TripleExtractor._register(cls, strategy_name)

    def __new__(cls, strategy_name: str, *args: Any, **kwargs: Any):
        if strategy_name not in cls.registry and strategy_name in cls.builtin:
            importlib.import_module(cls.builtin[strategy_name])
        KIF_Object._check_arg(
            strategy_name,
            strategy_name in cls.registry,
            f'no such triple extractor plugin "{strategy_name}"',
            TripleExtractor,
            'strategy_name',
            1,
            ValueError,
        )
        return super().__new__(cls.registry[strategy_name])

    def __init__(self, graph: bool = False, graph_path: str | Path = 'graph.png'):
        self._graph = graph
        self._graph_path = Path(graph_path)

    def extract(
        self,
        text: str,
        prompt=None,
        graph: bool | None = None,
        graph_path: str | Path | None = None,
    ) -> Iterator[Triple]:
        """Extracts triples from a text, lazily.

        The text is validated when called; extraction starts when the
        iterator is first advanced. Use ``list(extractor.extract(text))``
        for all the triples at once.

        Args:
            text (str): Input text to extract triples from.
            prompt: Optional prompt (used by LLM-based extractors).
            graph (bool, optional): Render a graph image of the triples
                once the iterator is exhausted. Defaults to the value given
                to the constructor.
            graph_path (str | Path, optional): Where to save the image.
                Defaults to the constructor's `graph_path`.
        """
        assert text and text.strip(), 'No text to extract triples from'

        def run() -> Iterator[Triple]:
            seen: list[Triple] = []
            for triple in self._extract(text, prompt):
                seen.append(triple)
                yield triple
            self._maybe_graph(seen, graph, graph_path)

        return run()

    def aextract(
        self,
        text: str,
        prompt=None,
        graph: bool | None = None,
        graph_path: str | Path | None = None,
    ) -> AsyncIterator[Triple]:
        """Async version of `extract`; does not block the event loop."""
        assert text and text.strip(), 'No text to extract triples from'

        async def run() -> AsyncIterator[Triple]:
            seen: list[Triple] = []
            async for triple in self._aextract(text, prompt):
                seen.append(triple)
                yield triple
            if self._graph if graph is None else graph:
                await asyncio.to_thread(self._maybe_graph, seen, True, graph_path)

        return run()

    def extract_batch(self, texts: list[str], prompt=None) -> Iterator[list[Triple]]:
        """Extracts the triples of each text, lazily.

        Yields one list per text, in order, as soon as it is ready.
        """
        assert all(t and t.strip() for t in texts), 'No text to extract triples from'

        def run() -> Iterator[list[Triple]]:
            for triples in self._extract_batch(texts, prompt):
                yield list(triples)

        return run()

    def aextract_batch(self, texts: list[str], prompt=None) -> AsyncIterator[list[Triple]]:
        """Async version of `extract_batch`."""
        assert all(t and t.strip() for t in texts), 'No text to extract triples from'
        return self._aextract_batch(texts, prompt)

    def iter_extract_batch(
        self, texts: Iterable[str], prompt=None,
    ) -> Iterator[list[Triple]]:
        """Extracts the triples of many texts lazily.

        Texts are taken `batch_size` at a time; the triples of each text
        are yielded, in order, as soon as they are ready.
        """
        group: list[str] = []
        for text in texts:
            group.append(text)
            if len(group) >= max(1, self.batch_size):
                yield from self.extract_batch(group, prompt)
                group = []
        if group:
            yield from self.extract_batch(group, prompt)

    async def aiter_extract_batch(
        self, texts: Iterable[str] | AsyncIterable[str], prompt=None,
    ) -> AsyncIterator[list[Triple]]:
        """Async version of `iter_extract_batch`; also accepts an async iterable."""
        size = max(1, self.batch_size)
        group: list[str] = []
        stream = texts if isinstance(texts, AsyncIterable) else _as_async(texts)
        async for text in stream:
            group.append(text)
            if len(group) >= size:
                async for triples in self.aextract_batch(group, prompt):
                    yield triples
                group = []
        if group:
            async for triples in self.aextract_batch(group, prompt):
                yield triples

    def _maybe_graph(self, triples: list[Triple], graph: bool | None,
                     graph_path: str | Path | None) -> None:
        if self._graph if graph is None else graph:
            self.to_graphviz(triples, graph_path or self._graph_path)

    @staticmethod
    def to_graphviz(triples: list[Triple], path: str | Path = 'graph.png') -> Path | None:
        """Renders the triples as a directed graph (subject -[predicate]-> object).

        Requires GraphViz (`dot`) in the PATH, except for the `.dot` extension,
        which just writes the DOT source.

        Returns:
            Path | None: The written file, or None if there were no triples.
        """
        if not triples:
            LOG.warning('No triples to draw; graph not generated.')
            return None

        def q(s: str) -> str:
            return '"' + s.replace('\\', '\\\\').replace('"', '\\"') + '"'

        dot = '\n'.join([
            'digraph G {', '  rankdir=LR;', '  node [shape=box, style=rounded];',
            *(f'  {q(t.subject)} -> {q(t.object)} [label={q(t.predicate)}];' for t in triples),
            '}'])

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fmt = path.suffix.lstrip('.').lower() or 'png'
        if fmt in ('dot', 'gv'):
            path.write_text(dot, encoding='utf-8')
            return path
        if shutil.which('dot') is None:
            raise RuntimeError(
                'GraphViz not found. Install it (apt-get install graphviz / '
                'brew install graphviz / winget install graphviz) and make sure `dot` is in the PATH.')
        subprocess.run(
            ['dot', f'-T{fmt}', '-o', str(path)],
            input=dot.encode('utf-8'), check=True, capture_output=True)
        return path

    @staticmethod
    def build_mentions(
        triples: list[Triple],
        text: str,
        context: str | None = None,
        language: str | None = None,
    ) -> list[tuple[Mention, Mention, Mention]]:
        """Builds the (subject, predicate, object) mentions of each triple.

        Subject and object are items, the predicate is a property; `text`
        is the text the triples come from and `context` its surroundings.
        """
        def m(term: str, entity_type: EntityType) -> Mention:
            return Mention(term=term, text=text, context=context,
                           entity_type=entity_type, language=language)

        return [(m(t.subject, EntityType.ITEM),
                 m(t.predicate, EntityType.PROPERTY),
                 m(t.object, EntityType.ITEM))
                for t in triples]

    @abstractmethod
    def _extract(self, text: str, prompt=None) -> Iterable[Triple]:
        """Core extraction logic to be implemented by subclasses.

        Returns the triples of the text: a list, or an iterator/generator
        that produces them as they are found.
        """
        ...

    async def _aextract(self, text: str, prompt=None) -> AsyncIterator[Triple]:
        """Runs `_extract` in a worker thread; override for native async.

        An override is an async generator (``async def`` with ``yield``).
        """
        for triple in await asyncio.to_thread(lambda: list(self._extract(text, prompt))):
            yield triple

    def _extract_batch(self, texts: list[str], prompt=None) -> Iterator[Iterable[Triple]]:
        """Extracts each text in turn; override to process them together.

        Yields the triples of each text, in order.
        """
        for text in texts:
            yield self._extract(text, prompt)

    async def _aextract_batch(self, texts: list[str], prompt=None) -> AsyncIterator[list[Triple]]:
        """Runs the batch at once, or the texts concurrently.

        A subclass that overrides `_extract_batch` gets it run in a worker
        thread; otherwise every text goes through `_aextract` concurrently.
        Yields the triples of each text, in order.
        """
        if type(self)._extract_batch is not TripleExtractor._extract_batch:
            batch = await asyncio.to_thread(
                lambda: [list(triples) for triples in self._extract_batch(texts, prompt)])
            for triples in batch:
                yield triples
            return

        async def collect(text: str) -> list[Triple]:
            return [t async for t in self._aextract(text, prompt)]

        tasks = [asyncio.ensure_future(collect(t)) for t in texts]
        try:
            for task in tasks:
                yield await task
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


async def _as_async(items: Iterable[str]) -> AsyncIterator[str]:
    for item in items:
        yield item
