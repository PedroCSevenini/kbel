# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0
#
# KBEL HTTP API.
#
#   docker build -t kbel-api .
#   docker build -t kbel-api --build-arg KBEL_EXTRAS=api,llm,similarity,mrebel .
#   docker run -p 8000:8000 --env-file .env kbel-api
#
# Build arguments:
#   KBEL_EXTRAS          extras to install; "api" is required (see the README's
#                        Installation table for the others).
#   INSTALL_JAVA         "true" installs Java, needed by the openie extractor.
#   PIP_EXTRA_INDEX_URL  extra package index, e.g. https://download.pytorch.org/whl/cpu
#                        for a CPU-only PyTorch (a much smaller image).
#
# Downloaded models (Hugging Face, spaCy, CoreNLP) are kept in /data, the home
# of the user that runs the server: mount a volume there to keep them.

# Python 3.13: kbel.search.wikidata_vdb uses TypeVar(default=...) (PEP 696).
FROM python:3.13-slim

ARG KBEL_EXTRAS=api,llm
ARG INSTALL_JAVA=false
ARG PIP_EXTRA_INDEX_URL=

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    KBEL_API_HOST=0.0.0.0 \
    KBEL_API_PORT=8000

# git: KIF is installed from its repository.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && if [ "$INSTALL_JAVA" = "true" ]; then \
         apt-get install -y --no-install-recommends default-jre-headless; \
       fi \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ${PIP_EXTRA_INDEX_URL:+--extra-index-url "$PIP_EXTRA_INDEX_URL"} ".[${KBEL_EXTRAS}]"

RUN useradd --create-home --home-dir /data --shell /usr/sbin/nologin kbel
USER kbel
VOLUME ["/data"]

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('KBEL_API_PORT', '8000'), timeout=4)"

CMD ["kbel-api"]
