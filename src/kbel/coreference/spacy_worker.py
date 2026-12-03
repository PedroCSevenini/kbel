# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""spaCy coreference worker: runs in the interpreter that has spaCy installed.

Standalone on purpose (standard library + spaCy only), since the spaCy
coreference model needs spaCy 3.3-3.7 and ``spacy-experimental``, which do
not install in recent Pythons. It reads one JSON request per line on stdin
and writes one JSON response per line on the original stdout; everything
else the libraries print goes to stderr.

    request:  {"id": 1, "texts": ["..."]}
    response: {"id": 1, "clusters": [[[[0, 11], [32, 35]], ...], ...]}
              {"id": 1, "error": "...", "type": "ValueError"}

`clusters` has one list per text, of clusters, each a list of
``[start, end]`` character offsets.
"""

import argparse
import json
import os
import sys
import traceback


def clusters_of(doc, prefix):
    groups = []
    for key, group in doc.spans.items():
        if key.startswith(prefix):
            number = key[len(prefix):].lstrip('_')
            groups.append((int(number) if number.isdigit() else 0,
                           [[span.start_char, span.end_char] for span in group]))
    return [spans for _, spans in sorted(groups)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--prefix', default='coref_clusters')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()

    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1, encoding='utf-8')
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    def send(message):
        protocol.write(json.dumps(message, ensure_ascii=False) + '\n')
        protocol.flush()

    try:
        import spacy
        if args.gpu:
            spacy.prefer_gpu()
        nlp = spacy.load(args.model)
    except Exception as e:
        send({'ready': False, 'error': str(e), 'type': type(e).__name__,
              'traceback': traceback.format_exc()})
        return 1
    send({'ready': True, 'model': args.model, 'pipes': list(nlp.pipe_names)})

    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        try:
            docs = list(nlp.pipe(request['texts']))
            send({'id': request['id'], 'clusters': [clusters_of(d, args.prefix) for d in docs]})
        except Exception as e:
            send({'id': request.get('id'), 'error': str(e), 'type': type(e).__name__,
                  'traceback': traceback.format_exc()})
    return 0


if __name__ == '__main__':
    sys.exit(main())
