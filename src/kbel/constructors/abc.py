# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import importlib
import logging
from collections.abc import AsyncIterator, Iterator
from typing import TYPE_CHECKING, Any, ClassVar, Final

from kif_lib import KIF_Object, Statement

if TYPE_CHECKING:
    from kbel.core.kbel import KBEL

LOG = logging.getLogger(__name__)

_DONE = object()


class Constructor:
    """Base class for end-to-end knowledge graph construction solutions.

    Some solutions turn a text into statements without going through the
    stages of KBEL (extraction, search, disambiguation). A constructor wraps
    one of them behind the same call as the built-in pipeline:

        kbel = KBEL('my-solution')
        for statement in kbel.construct(text):
            ...

    Plugins are created by name, ``Constructor('my-solution', ...)``. The
    ones shipped with KBEL (`builtin`) are imported on first use; a custom
    plugin is available once the module that defines it is imported.

    Implement one of:

    - `_construct(text, language)`: a (sync) generator or iterator of
      statements, consumed lazily. `construct` iterates it in the caller's
      thread; `aconstruct` pulls it from a worker thread, so the event loop
      is never blocked.
    - `_aconstruct(text, language)`: an async generator of statements, for
      solutions with a natively async backend.

    The constructor is bound to its `KBEL` (``self.kbel``) when it is
    attached, so a solution that only replaces some stages can still use
    the knowledge base, the extractor or the disambiguator of the instance.

    Args:
        strategy_name: Name of the constructor plugin.
    """

    strategy_name: ClassVar[str]
    registry: Final[dict[str, type['Constructor']]] = {}
    builtin: Final[dict[str, str]] = {
        'llm': 'kbel.constructors.llm',
        'mcp-agent': 'kbel.constructors.mcp_agent',
    }

    kbel: 'KBEL | None' = None

    @classmethod
    def _register(cls, constructor: type['Constructor'], strategy_name: str):
        constructor.strategy_name = strategy_name
        cls.registry[strategy_name] = constructor

    @classmethod
    def __init_subclass__(cls, strategy_name: str):
        Constructor._register(cls, strategy_name)

    @classmethod
    def is_known(cls, name: str) -> bool:
        """Whether `name` is a registered or built-in constructor."""
        return name in cls.registry or name in cls.builtin

    def __new__(cls, strategy_name: str, *args: Any, **kwargs: Any):
        if strategy_name not in cls.registry and strategy_name in cls.builtin:
            importlib.import_module(cls.builtin[strategy_name])
        KIF_Object._check_arg(
            strategy_name,
            strategy_name in cls.registry,
            f'no such constructor plugin "{strategy_name}"',
            Constructor,
            'strategy_name',
            1,
            ValueError,
        )
        return super().__new__(cls.registry[strategy_name])

    def __init__(self, *args: Any, **kwargs: Any):
        pass

    def bind(self, kbel: 'KBEL') -> None:
        """Called when the constructor is attached to a `KBEL`."""
        self.kbel = kbel

    def construct(self, text: str, language: str | None = None) -> Iterator[Statement]:
        """Builds statements from a text (iterator), as they are produced."""
        assert text and text.strip(), 'No text to construct statements from'
        if type(self)._construct is not Constructor._construct:
            return iter(self._construct(text, language))
        from kbel.core.kbel import _iterate_sync
        return _iterate_sync(self.aconstruct(text, language))

    def aconstruct(self, text: str, language: str | None = None) -> AsyncIterator[Statement]:
        """Async version of `construct` (async iterator)."""
        assert text and text.strip(), 'No text to construct statements from'
        return self._aconstruct(text, language)

    def _construct(self, text: str, language: str | None = None) -> Iterator[Statement]:
        raise NotImplementedError(
            f'{type(self).__name__} must implement `_construct` or `_aconstruct`.')

    async def _aconstruct(self, text: str, language: str | None = None) -> AsyncIterator[Statement]:
        """Runs `_construct` in a worker thread, one statement at a time."""
        iterator = iter(self._construct(text, language))
        try:
            while True:
                item = await asyncio.to_thread(next, iterator, _DONE)
                if item is _DONE:
                    return
                yield item
        finally:
            close = getattr(iterator, 'close', None)
            if close is not None:
                close()
