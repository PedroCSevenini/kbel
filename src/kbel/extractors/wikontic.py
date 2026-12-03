# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

import contextlib
import copy
import logging
import os
import threading
import uuid
from pathlib import Path
from collections.abc import Iterator
from typing import Any

from kbel.core.triple import Triple

from .abc import TripleExtractor

LOG = logging.getLogger(__name__)

OPENROUTER_ENDPOINT = 'https://openrouter.ai/api/v1'
API_KEY_ENV_VARS = ('OPENROUTER_API_KEY', 'LLM_API_KEY', 'OPENROUTER_KEY', 'KEY', 'OPENAI_API_KEY')


class WikonticTripleExtractor(TripleExtractor, strategy_name='wikontic'):
    """Triple extraction with Wikontic (https://github.com/screemix/Wikontic).

    Wikontic extracts ``(subject, relation, object)`` triplets with an LLM
    (also proposing the types of subject and object and the qualifiers of
    the triplet) and then refines them with embedding retrieval and LLM
    reranking. Two modes:

    - ``structured=True`` (default): the refinement is done against a
      Wikidata-derived ontology: entity types and relations are matched to
      Wikidata classes and properties, entity names are consolidated, and
      only the triplets that satisfy the property constraints are kept.
      Relations come out as Wikidata property labels (*date of birth*).
    - ``structured=False``: the *dynamic* mode, without ontology: entity
      names and relations are only aligned with those already extracted
      for the same sample.

    The triples are names, so they go through KBEL's search and
    disambiguation like those of any other extractor::

        kbel = KBEL('wikidata', disambiguator='sim', extractor='wikontic')

    Paragraphs are extracted in groups of `batch_size`; the units of a
    group are one Wikontic *sample*, which shares entity names between
    them. Each text costs several LLM calls: this extractor is slow. In structured mode `workers` runs the
    refinement of the triplets of a text in parallel (Wikontic's
    ``ParallelStructuredInferenceWithDB``): types and relations of all the
    triplets are refined concurrently, and the entity names in groups that
    can never merge with each other, and the groups of different samples
    (`batch_size` units each) are processed concurrently. Question answering is not used. The
    qualifiers are not returned as triples; `extract_raw` gives the
    unrefined answer of the model with types and qualifiers.

    In structured mode the ontology is embedded with `facebook/contriever`
    into a vector database when the extractor is created, which takes a few
    minutes: with the default in-memory Qdrant this happens once per
    process. Use a persistent database (`mongo_uri` or a Qdrant server in
    `qdrant_url`) and `reuse_ontology=True` to build it only once, or give a
    ready one in `ontology_db`.

    Requires Wikontic: ``pip install "kbel[wikontic]"``. Wikontic is MIT
    licensed.

    Args:
        structured: Use the Wikidata ontology (default) or the dynamic mode.
        model: LLM model id (OpenAI-compatible API).
        api_key: API key; otherwise read from ``OPENROUTER_API_KEY``,
            ``LLM_API_KEY``, ``OPENROUTER_KEY``, ``KEY`` or ``OPENAI_API_KEY``.
        base_url: Endpoint of the API (default: OpenRouter).
        proxy: Optional HTTP proxy for the API calls.
        language: ``'en'`` or ``'ru'``: Wikontic's prompts and ontology.
        batch_size: Units (paragraphs) per group (one Wikontic sample). Groups run
            concurrently, so smaller groups are faster (on three DocRED
            documents, 2 took 25-37 s each against 55-87 s with 8) and larger
            ones share entity names across more sentences.
        workers: Threads that refine the triplets of a text in parallel
            (structured mode; 1 runs Wikontic's sequential pipeline). The
            dynamic mode has no parallel version and ignores it.
        backend: ``'qdrant'`` or ``'mongodb'``.
        qdrant_url: Qdrant URL, or ``':memory:'``.
        qdrant_api_key: Qdrant API key.
        mongo_uri: MongoDB Atlas (Local) URI, for ``backend='mongodb'``.
        ontology_database: Name of the ontology database (structured).
        triplets_database: Name of the database that holds the graph.
        device: Device of the embedding model (None: automatic).
        embedding_model: Wikontic embedding model (None: its default).
        unidecode: Transliterate entity names to ASCII, as Wikontic does by
            default for English. Off here, so that names keep their accents
            and match the knowledge base; ``None`` uses Wikontic's default.
        include_ontology_filtered: Also return the triplets that violated
            the ontology constraints (structured; off: they are dropped).
        reuse_ontology: Do not rebuild an ontology database that already
            has data (persistent backends).
        mappings_dir: Directory of Wikontic's ontology mapping files, also
            read from ``WIKONTIC_MAPPINGS_DIR``. Only needed when the
            installed Wikontic does not include them (an older install).
        ontology_db, triplets_db: Ready Wikontic storage backends.
        extractor: A ready Wikontic `LLMTripletExtractor`.
        inference: A ready Wikontic inference object (`StructuredInferenceWithDB`
            or `InferenceWithDB`); replaces everything that builds it.
    """

    DEFAULT_MODEL = 'openai/gpt-4o-mini'

    unit = 'paragraph'
    max_unit_words = 250

    def __init__(
        self,
        strategy_name: str,
        structured: bool = True,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        base_url: str = OPENROUTER_ENDPOINT,
        proxy: str | None = None,
        language: str = 'en',
        batch_size: int = 2,
        workers: int = 8,
        backend: str = 'qdrant',
        qdrant_url: str = ':memory:',
        qdrant_api_key: str | None = None,
        mongo_uri: str = 'mongodb://localhost:27018/?directConnection=true',
        ontology_database: str = 'wikidata_ontology',
        triplets_database: str = 'kbel_wikontic',
        device: str | None = None,
        embedding_model: str | None = None,
        unidecode: bool | None = False,
        include_ontology_filtered: bool = False,
        reuse_ontology: bool = False,
        mappings_dir: str | None = None,
        ontology_db: Any = None,
        triplets_db: Any = None,
        extractor: Any = None,
        inference: Any = None,
        graph: bool = False,
        graph_path: str | Path = 'graph.png',
    ):
        assert strategy_name == self.strategy_name
        super().__init__(graph=graph, graph_path=graph_path)
        if batch_size < 1 or workers < 1:
            raise ValueError('batch_size and workers must be positive integers.')
        self.structured = structured
        self.workers = workers
        self.batch_size = batch_size
        self.unidecode = unidecode
        self.include_ontology_filtered = include_ontology_filtered
        self._lock = threading.Lock()
        self._extractor = extractor
        self._inference = inference
        if self._inference is None:
            llm = self._extractor or self._llm(model, api_key, base_url, proxy, language)
            self._extractor = llm
            factory = ((lambda: copy.copy(llm)) if extractor is not None else
                       (lambda: self._llm(model, api_key, base_url, proxy, language)))
            self._inference = self._build(
                structured, llm, factory, workers, language, backend, qdrant_url, qdrant_api_key,
                mongo_uri, ontology_database, triplets_database, device, embedding_model,
                reuse_ontology, mappings_dir or os.environ.get('WIKONTIC_MAPPINGS_DIR'),
                ontology_db, triplets_db)
        elif self._extractor is None:
            self._extractor = getattr(self._inference, 'extractor', None)
        self._parallel = structured and getattr(self._inference, 'max_workers', 1) > 1

    @staticmethod
    def _llm(model: str, api_key: str | None, base_url: str, proxy: str | None,
             language: str) -> Any:
        try:
            from wikontic.utils.language_config import prompt_folder_for_language
            from wikontic.utils.openai_utils import LLMTripletExtractor
        except ImportError as e:
            raise ImportError(
                "Wikontic is not installed. Install it with: pip install 'kbel[wikontic]' "
                "(or: pip install 'wikontic @ git+https://github.com/marcelomachado/Wikontic.git@main')."
            ) from e
        key = api_key or next((os.environ[n] for n in API_KEY_ENV_VARS if os.environ.get(n)), None)
        if not key:
            raise ValueError(
                'Wikontic needs an LLM API key: pass `api_key` or set '
                f'{" or ".join(API_KEY_ENV_VARS[:2])}.')
        return LLMTripletExtractor(
            api_key=key, base_url=base_url, model=model, proxy=proxy,
            prompt_folder_path=str(prompt_folder_for_language(language)))

    @staticmethod
    def _build(structured, extractor, factory, workers, language, backend, qdrant_url, qdrant_api_key, mongo_uri,
               ontology_database, triplets_database, device, embedding_model, reuse_ontology,
               mappings_dir, ontology_db, triplets_db) -> Any:
        common = {'backend': backend, 'mongo_uri': mongo_uri, 'qdrant_url': qdrant_url,
                  'qdrant_api_key': qdrant_api_key}
        if not structured:
            from wikontic.create_triplets_db import create_triplets_database
            from wikontic.utils.dynamic_aligner import Aligner
            from wikontic.utils.inference_with_db import InferenceWithDB
            from wikontic.utils.language_config import default_embedding_model_for_language

            if triplets_db is None:
                triplets_db = create_triplets_database(
                    db_name=triplets_database, drop_collections=True, **common)
            aligner = Aligner(
                triplets_db=triplets_db, device=device,
                embedding_model=embedding_model or default_embedding_model_for_language(language))
            return InferenceWithDB(extractor, aligner, triplets_db, language=language)

        from wikontic.create_ontological_triplets_db import create_ontological_triplets_database
        from wikontic.create_wikidata_ontology_db import create_wikidata_ontology_database
        from wikontic.utils.structured_aligner import Aligner
        from wikontic.utils.structured_inference_with_db import StructuredInferenceWithDB

        if ontology_db is None:
            try:
                ontology_db = create_wikidata_ontology_database(
                    database=ontology_database, language=language, mappings_dir=mappings_dir,
                    drop_collections=not reuse_ontology, **common)
            except FileNotFoundError as e:
                raise FileNotFoundError(
                    f'{e}\nThe installed Wikontic does not include its ontology mappings. '
                    "Reinstall it with `pip install --force-reinstall --no-deps 'wikontic @ "
                    "git+https://github.com/marcelomachado/Wikontic.git@main'` or pass `mappings_dir`."
                ) from e
        if triplets_db is None:
            triplets_db = create_ontological_triplets_database(
                db_name=triplets_database, drop_collections=True, **common)
        aligner = Aligner(ontology_db=ontology_db, triplets_db=triplets_db, device=device,
                          embedding_model=embedding_model, language=language)
        if workers > 1:
            from wikontic.utils.structured_inference_with_db_doc_parallelized import (
                ParallelStructuredInferenceWithDB,
            )
            embedding_lock = threading.Lock()

            def serialized(function):
                def call(*args, **kwargs):
                    with embedding_lock:
                        return function(*args, **kwargs)
                return call

            for name in ('get_embeddings', 'get_embedding'):
                if hasattr(aligner, name):
                    setattr(aligner, name, serialized(getattr(aligner, name)))
            return ParallelStructuredInferenceWithDB(
                factory, aligner, triplets_db, language=language, max_workers=workers)
        return StructuredInferenceWithDB(extractor, aligner, triplets_db, language=language)

    @property
    def inference(self) -> Any:
        """Wikontic's inference object (structured or dynamic)."""
        return self._inference

    @property
    def extractor(self) -> Any:
        """Wikontic's `LLMTripletExtractor`."""
        return self._extractor

    def extract_raw(self, text: str, prompt: str | None = None) -> list[dict[str, Any]]:
        """What the model answers, before any refinement.

        Each triplet is a dictionary with ``subject``, ``relation``,
        ``object``, ``subject_type``, ``object_type`` and ``qualifiers`` (a
        list of ``{relation, object}``). An answer that is not the expected
        JSON gives an empty list.
        """
        answer = self._extractor.get_completion(
            system_prompt=prompt or self._extractor.prompts['triplet_extraction'],
            user_prompt=f'Text: "{text}"')
        triplets = answer.get('triplets') if isinstance(answer, dict) else None
        if not isinstance(triplets, list):
            LOG.warning('Wikontic answered something that is not a list of triplets: %r',
                        str(answer)[:200])
            return []
        return [t for t in triplets if isinstance(t, dict)]

    def triples(self, text: str, sample_id: str | None = None,
                source_text_id: str | None = None) -> list[Triple]:
        """The triples Wikontic extracts and refines from one text.

        Thread-safe. With the sequential pipeline calls are serialized; with
        the parallel one (`workers > 1`) calls of different samples run
        concurrently (the embedding model is used one call at a time) and
        the texts of one sample must be given in order. Texts with the same
        `sample_id` share entity names.
        """
        sample_id = sample_id or uuid.uuid4().hex
        with contextlib.nullcontext() if self._parallel else self._lock:
            if self.structured:
                _, final, _, filtered = self._inference.extract_triplets_with_ontology_filtering(
                    text, sample_id=sample_id, source_text_id=source_text_id,
                    use_unidecode=self.unidecode)
                chosen = final + (filtered if self.include_ontology_filtered else [])
            else:
                _, chosen, *_ = self._inference.extract_triplets_and_add_to_db(
                    text, source_text_id, sample_id)
        triples: dict[tuple[str, str, str], Triple] = {}
        for t in chosen:
            key = tuple(' '.join(str(t.get(k) or '').split())
                        for k in ('subject', 'relation', 'object'))
            if all(key):
                triples.setdefault(key, Triple(*key))
        return list(triples.values())

    def _extract(self, text: str, prompt: Any = None) -> Iterator[Triple]:
        [triples] = self._extract_batch([text], prompt)
        return iter(triples)

    def _extract_batch(self, texts: list[str], prompt: Any = None) -> Iterator[list[Triple]]:
        if prompt is not None:
            LOG.debug('`prompt` has no effect in the wikontic extractor.')
        sample_id = uuid.uuid4().hex
        for i, text in enumerate(texts):
            yield self.triples(text, sample_id, str(i))
