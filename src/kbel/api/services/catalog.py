# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""The plugins a pipeline can use, and the options each one accepts."""

import enum
import importlib
import importlib.util
import inspect
import json
import re
import shutil
import typing
from pathlib import PurePath
from typing import Any

from kif_lib.search import Search

from kbel.api.errors import NotFoundError
from kbel.constructors import Constructor
from kbel.coreference import CoreferenceResolver
from kbel.disambiguators import Disambiguator
from kbel.extractors import TripleExtractor


class ComponentKind(str, enum.Enum):
    """The kinds of component of a pipeline, as named in the URLs."""

    EXTRACTORS = 'extractors'
    DISAMBIGUATORS = 'disambiguators'
    COREFERENCE_RESOLVERS = 'coreference-resolvers'
    KNOWLEDGE_BASES = 'knowledge-bases'
    CONSTRUCTORS = 'constructors'


_PLUGIN_BASES: dict[ComponentKind, Any] = {
    ComponentKind.EXTRACTORS: TripleExtractor,
    ComponentKind.DISAMBIGUATORS: Disambiguator,
    ComponentKind.COREFERENCE_RESOLVERS: CoreferenceResolver,
    ComponentKind.CONSTRUCTORS: Constructor,
}

#: (kind, plugin) -> (KBEL extra, what it needs). A need is a Python module,
#: or ``bin:<name>`` for an executable. Keep in sync with the extras of
#: pyproject.toml; it only informs the listing, plugins check for themselves.
REQUIREMENTS: dict[tuple[ComponentKind, str], tuple[str, tuple[str, ...]]] = {
    (ComponentKind.EXTRACTORS, 'mrebel'): ('mrebel', ('torch', 'transformers')),
    (ComponentKind.EXTRACTORS, 'openie'): ('openie', ('bin:java',)),
    (ComponentKind.EXTRACTORS, 'relik'): ('relik', ()),
    (ComponentKind.EXTRACTORS, 'relik-cie'): ('relik', ()),
    (ComponentKind.EXTRACTORS, 'kggen'): ('kggen', ('kg_gen',)),
    (ComponentKind.EXTRACTORS, 'kggen-cluster'): ('kggen', ('kg_gen',)),
    (ComponentKind.EXTRACTORS, 'llm'): ('llm', ('langchain',)),
    (ComponentKind.EXTRACTORS, 'wikontic'): ('wikontic', ('wikontic',)),
    (ComponentKind.DISAMBIGUATORS, 'sim'): ('similarity', ('sentence_transformers',)),
    (ComponentKind.DISAMBIGUATORS, 'llm'): ('llm', ('langchain',)),
    (ComponentKind.COREFERENCE_RESOLVERS, 'fastcoref'): ('coreference', ('fastcoref', 'spacy')),
    (ComponentKind.CONSTRUCTORS, 'llm'): ('llm', ('langchain',)),
}

#: Constructor arguments that are never options: names, or file outputs.
_SKIPPED = frozenset({'self', 'strategy_name', 'search_name', 'graph', 'graph_path'})
#: Knowledge bases get their `limit` from the pipeline's `search_limit`.
_SKIPPED_SEARCH = _SKIPPED | {'limit', 'context', 'debug'}

#: Names allowed in the annotation of an option; any other means an object
#: that only Python callers can pass (a loaded model, a server handle, ...).
_PLAIN_TYPES = frozenset({
    'str', 'int', 'float', 'bool', 'None', 'NoneType', 'dict', 'list', 'tuple',
    'Any', 'Optional', 'Union', 'Literal', 'Path', 'TTextLanguage', 'Sequence',
    'typing', 'pathlib', '_local', 'collections', 'abc',
})
_OBJECT = object()


def names(kind: ComponentKind) -> list[str]:
    """The names of the components of a kind, shipped or registered."""
    if kind is ComponentKind.KNOWLEDGE_BASES:
        return sorted(Search.registry)
    base = _PLUGIN_BASES[kind]
    return sorted(set(base.builtin) | set(base.registry))


def summary(kind: ComponentKind, name: str) -> dict[str, Any]:
    """Name, description and availability of a component."""
    if name not in names(kind):
        raise NotFoundError(f'No {kind.value[:-1].replace("-", " ")} named "{name}".')
    cls, error = _load(kind, name)
    extra, needs = REQUIREMENTS.get((kind, name), (None, ()))
    missing = [need.removeprefix('bin:') for need in needs if not _installed(need)]
    return {
        'name': name,
        'description': _first_line(cls.__doc__) if cls is not None else None,
        'extra': extra,
        'available': error is None and not missing,
        'missing': missing,
        'error': error,
    }


def detail(kind: ComponentKind, name: str) -> dict[str, Any]:
    """`summary` plus the options of the component's constructor."""
    info = summary(kind, name)
    cls, _ = _load(kind, name)
    skipped = _SKIPPED_SEARCH if kind is ComponentKind.KNOWLEDGE_BASES else _SKIPPED
    info['parameters'] = parameters(cls, skipped) if cls is not None else []
    return info


def parameters(cls: type, skipped: frozenset[str] = _SKIPPED) -> list[dict[str, Any]]:
    """The JSON-friendly options of `cls`'s constructor.

    Follows ``**kwargs`` up the class hierarchy, so the options a plugin
    forwards to its base class are listed too.
    """
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for klass in cls.__mro__:
        if klass is object or '__init__' not in vars(klass):
            continue
        forwards = False
        for p in inspect.signature(klass.__init__).parameters.values():
            if p.kind is p.VAR_KEYWORD:
                forwards = True
                continue
            if p.kind is p.VAR_POSITIONAL or p.name in skipped or p.name in seen:
                continue
            seen.add(p.name)
            annotation = _annotation(p.annotation)
            if annotation is _OBJECT:
                continue
            type_name, choices = annotation
            required = p.default is p.empty
            found.append({
                'name': p.name,
                'type': type_name,
                'required': required,
                'default': None if required else _jsonable(p.default),
                'choices': choices,
            })
        if not forwards:
            break
    return found


def _load(kind: ComponentKind, name: str) -> tuple[type | None, str | None]:
    """The class of a component, importing a shipped plugin if needed."""
    if kind is ComponentKind.KNOWLEDGE_BASES:
        return Search.registry.get(name), None
    base = _PLUGIN_BASES[kind]
    if name not in base.registry and name in base.builtin:
        try:
            importlib.import_module(base.builtin[name])
        except ImportError as e:
            return None, str(e)
    return base.registry.get(name), None


def _installed(need: str) -> bool:
    if need.startswith('bin:'):
        return shutil.which(need[4:]) is not None
    try:
        return importlib.util.find_spec(need) is not None
    except (ImportError, ValueError):
        return False


def _first_line(doc: str | None) -> str | None:
    doc = inspect.cleandoc(doc) if doc else ''
    return doc.splitlines()[0] if doc else None


def _annotation(annotation: Any) -> Any:
    """``(type name, choices)`` of an annotation, or `_OBJECT`."""
    if annotation is inspect.Parameter.empty:
        return None, None
    text = annotation if isinstance(annotation, str) else inspect.formatannotation(annotation)
    if text in ('Any', 'typing.Any'):
        return _OBJECT
    tokens = set(re.findall(r'[A-Za-z_]\w*', re.sub(r"'[^']*'|\"[^\"]*\"", '', text)))
    if tokens - _PLAIN_TYPES:
        return _OBJECT
    choices = None if isinstance(annotation, str) else _literal_choices(annotation)
    for prefix in ('typing.', 'pathlib._local.', 'pathlib.', 'collections.abc.'):
        text = text.replace(prefix, '')
    return text, choices


def _literal_choices(annotation: Any) -> list[Any] | None:
    if typing.get_origin(annotation) is typing.Literal:
        return list(typing.get_args(annotation))
    for arg in typing.get_args(annotation):
        choices = _literal_choices(arg)
        if choices is not None:
            return choices
    return None


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, enum.Enum):
        return value.value
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)
