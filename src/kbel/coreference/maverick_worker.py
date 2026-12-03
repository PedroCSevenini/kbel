# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""Maverick coreference worker: runs in the interpreter that has `maverick-coref`.

Standalone on purpose (standard library + maverick-coref only), since the
package pins old versions of protobuf, nltk and sentencepiece. It reads one
JSON request per line on stdin and writes one JSON response per line on
the original stdout; everything else the libraries print goes to stderr.

    request:  {"id": 1, "texts": ["..."]}
    response: {"id": 1, "clusters": [[[[0, 11], [32, 35]], ...], ...]}
              {"id": 1, "error": "...", "type": "ValueError"}

`clusters` has one list per text, of clusters, each a list of
``[start, end]`` character offsets (end exclusive).
"""

import argparse
import json
import os
import sys
import traceback


def allow_checkpoint_classes():
    """Maverick's checkpoints hold OmegaConf objects, which recent versions
    of torch refuse to unpickle unless they are allowed explicitly (the
    rest of the restrictions of ``weights_only`` stay)."""
    import collections
    import typing

    import torch
    if not hasattr(torch.serialization, 'add_safe_globals'):
        return
    try:
        from omegaconf import DictConfig, ListConfig
        from omegaconf.base import ContainerMetadata, Metadata
        from omegaconf.nodes import AnyNode, BooleanNode, FloatNode, IntegerNode, StringNode
    except ImportError:
        return
    torch.serialization.add_safe_globals([
        DictConfig, ListConfig, ContainerMetadata, Metadata,
        AnyNode, BooleanNode, FloatNode, IntegerNode, StringNode,
        typing.Any, collections.defaultdict, dict, list])


def pick_device(requested):
    import torch
    if requested != 'auto':
        return requested
    if torch.cuda.is_available():
        return 'cuda:0'
    return 'cpu'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()

    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1, encoding='utf-8')
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    def send(message):
        protocol.write(json.dumps(message, ensure_ascii=False) + '\n')
        protocol.flush()

    try:
        allow_checkpoint_classes()
        from maverick import Maverick
        device = pick_device(args.device)
        model = Maverick(args.model, device=device)
        if not device.startswith('cuda'):
            model.model.float()
    except Exception as e:
        send({'ready': False, 'error': str(e), 'type': type(e).__name__,
              'traceback': traceback.format_exc()})
        return 1
    send({'ready': True, 'model': args.model, 'device': device})

    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        try:
            clusters = []
            for text in request['texts']:
                result = model.predict(text)
                offsets = result.get('clusters_char_offsets') or []
                clusters.append([[[start, end + 1] for start, end in cluster]
                                 for cluster in offsets])
            send({'id': request['id'], 'clusters': clusters})
        except Exception as e:
            send({'id': request.get('id'), 'error': str(e), 'type': type(e).__name__,
                  'traceback': traceback.format_exc()})
    return 0


if __name__ == '__main__':
    sys.exit(main())
