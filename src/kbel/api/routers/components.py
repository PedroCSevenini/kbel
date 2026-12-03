# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""Routes that list the components a pipeline can use, and their options."""

from fastapi import APIRouter

from kbel.api.schemas import ComponentDetail, ComponentSummary
from kbel.api.services import catalog
from kbel.api.services.catalog import ComponentKind

router = APIRouter(tags=['Components'])

_LABELS = {
    ComponentKind.EXTRACTORS: 'triple extractors',
    ComponentKind.DISAMBIGUATORS: 'disambiguators',
    ComponentKind.COREFERENCE_RESOLVERS: 'coreference resolvers',
    ComponentKind.KNOWLEDGE_BASES: 'knowledge bases',
    ComponentKind.CONSTRUCTORS: 'constructors (end-to-end solutions)',
}


def _add_routes(kind: ComponentKind) -> None:
    label = _LABELS[kind]
    key = kind.name.lower()

    # Plain functions: listing may import plugin modules, so it runs in a
    # worker thread rather than on the event loop.
    @router.get(f'/{kind.value}', response_model=list[ComponentSummary],
                summary=f'List the {label}', operation_id=f'list_{key}')
    def list_components() -> list[dict]:
        return [catalog.summary(kind, name) for name in catalog.names(kind)]

    @router.get(f'/{kind.value}/{{name}}', response_model=ComponentDetail,
                summary=f'Describe one of the {label} and its options',
                operation_id=f'get_{key}')
    def get_component(name: str) -> dict:
        return catalog.detail(kind, name)


for _kind in ComponentKind:
    _add_routes(_kind)
