# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""Unit tests of the API's settings, serializers and helpers."""

from pathlib import Path
from typing import Any, Literal

import pytest

pytest.importorskip('fastapi')

from kif_lib import (
    IRI,
    ExternalId,
    Item,
    Property,
    Quantity,
    String,
    Text,
    Time,
    TimeDatatype,
)

from kbel.api.serializers import datatype_name, value_to_dict
from kbel.api.services.catalog import parameters
from kbel.api.services.pipelines import mask_secrets
from kbel.api.settings import DEFAULT_PIPELINE, Settings

WD = 'http://www.wikidata.org/entity/'


def test_settings_from_environment():
    settings = Settings.from_env({
        'KBEL_API_PORT': '9000',
        'KBEL_API_MAX_PIPELINES': '2',
        'KBEL_API_DEFAULT_PIPELINE': '{"knowledge_base": "dbpedia"}',
        'KBEL_API_CORS_ORIGINS': 'http://localhost:5173, http://example.org',
    })
    assert settings.port == 9000 and settings.max_pipelines == 2
    assert settings.default_pipeline == {'knowledge_base': 'dbpedia'}
    assert settings.cors_origins == ('http://localhost:5173', 'http://example.org')
    assert settings.host == '127.0.0.1'


def test_settings_defaults():
    settings = Settings.from_env({})
    assert settings.default_pipeline == DEFAULT_PIPELINE and settings.cors_origins == ()


def test_settings_reject_bad_values():
    with pytest.raises(ValueError, match='not valid JSON'):
        Settings.from_env({'KBEL_API_DEFAULT_PIPELINE': '{nope'})
    with pytest.raises(ValueError):
        Settings(max_pipelines=0)


@pytest.mark.parametrize('value, expected', [
    (Item(WD + 'Q1'), {'type': 'item', 'iri': WD + 'Q1'}),
    (Property(WD + 'P569', TimeDatatype()),
     {'type': 'property', 'iri': WD + 'P569', 'datatype': 'time'}),
    (Quantity(5, Item(WD + 'Q11573')), {'type': 'quantity', 'amount': '5', 'unit': WD + 'Q11573'}),
    (Text('olá', 'pt'), {'type': 'text', 'value': 'olá', 'language': 'pt'}),
    (String('abc'), {'type': 'string', 'value': 'abc'}),
    (ExternalId('0000-0001'), {'type': 'external_id', 'value': '0000-0001'}),
    (IRI('http://example.org'), {'type': 'iri', 'iri': 'http://example.org'}),
])
def test_value_to_dict(value, expected):
    assert value_to_dict(value) == expected


def test_time_to_dict():
    value = value_to_dict(Time('1912-06-23', Time.DAY))
    assert value == {'type': 'time', 'value': '1912-06-23T00:00:00+00:00', 'precision': 'day'}


def test_datatype_name():
    assert datatype_name(TimeDatatype()) == 'time'
    assert datatype_name(None) is None


def test_mask_secrets():
    options = {'model_apikey': 'sk-1', 'api_key': '${KEY}', 'max_tokens': 10, 'label': 'x',
               'model_params': {'token': 't'}}
    assert mask_secrets(options) == {'model_apikey': '***', 'api_key': '${KEY}',
                                     'max_tokens': 10, 'label': 'x',
                                     'model_params': {'token': '***'}}


class SomeClient:
    """Stands for an object only Python callers can pass."""


class _Base:
    def __init__(self, shared: int = 1):
        pass


class _Plugin(_Base):
    def __init__(self, strategy_name: str, mode: Literal['a', 'b'] = 'a', path: Path = Path('x'),
                 model: Any = None, client: SomeClient | None = None,
                 needed: str | None = None, **kwargs: Any):
        super().__init__(**kwargs)


def test_parameters():
    found = {p['name']: p for p in parameters(_Plugin)}
    assert list(found) == ['mode', 'path', 'needed', 'shared']   # objects are left out
    assert found['mode']['choices'] == ['a', 'b'] and found['mode']['default'] == 'a'
    assert found['path']['default'] == 'x' and found['path']['type'] == 'Path'
    assert found['shared'] == {'name': 'shared', 'type': 'int', 'required': False,
                               'default': 1, 'choices': None}
