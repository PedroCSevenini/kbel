# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""KBEL: knowledge graph construction from text, and the NLP tasks that make it up.

Coreference resolution, triple extraction, entity linking and disambiguation are
plugins that work together as a pipeline (`KBEL.construct`) or on their own.
"""

from kbel.constructors import Constructor
from kbel.core.candidate import Candidate
from kbel.core.kbel import KBEL
from kbel.core.mention import EntityType, Mention
from kbel.core.results import DisambiguationResult, LinkResult
from kbel.core.triple import Triple
from kbel.coreference import CoreferenceResolver
from kbel.disambiguators import Disambiguator
from kbel.extractors import TripleExtractor

__all__ = [
    'KBEL',
    'Candidate',
    'Constructor',
    'CoreferenceResolver',
    'Disambiguator',
    'DisambiguationResult',
    'EntityType',
    'LinkResult',
    'Mention',
    'Triple',
    'TripleExtractor',
]
