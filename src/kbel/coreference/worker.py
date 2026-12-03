# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

import atexit
import collections
import itertools
import json
import logging
import os
import subprocess
import threading
import time
from typing import Any

LOG = logging.getLogger(__name__)


class JsonLinesWorker:
    """A model that lives in another Python interpreter, talking over pipes.

    The worker script reads one JSON request per line on stdin and writes
    one JSON response per line on the original stdout. The first line it
    writes is ``{"ready": true}`` (or ``{"ready": false, "error": ...}``
    when the model does not load); a response to a request repeats its
    ``id``, or has an ``error``. Requests are serialized (one at a time).

    Args:
        command: The command that starts the worker.
        label: Name used in messages (``"spaCy"``).
        error: Exception class raised for any failure.
        start_timeout: Seconds to wait for the model to load.
        env: Extra environment variables of the process.
    """

    def __init__(self, command: list[str], label: str, error: type[Exception] = RuntimeError,
                 start_timeout: float = 900, env: dict[str, str] | None = None):
        self.label = label
        self._error = error
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._stderr: collections.deque[str] = collections.deque(maxlen=50)
        LOG.info('Starting %s: %s', label, ' '.join(command))
        environment = {**os.environ, 'PYTHONUNBUFFERED': '1', 'TOKENIZERS_PARALLELISM': 'false',
                       **(env or {})}
        self._process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', bufsize=1, env=environment)
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        atexit.register(self.close)
        self.ready = self._await_ready(start_timeout)

    def _drain_stderr(self) -> None:
        for line in self._process.stderr:
            line = line.rstrip()
            if line:
                self._stderr.append(line)
                LOG.debug('[%s] %s', self.label, line)

    def _read(self, timeout: float | None) -> dict[str, Any]:
        result: dict[str, Any] = {}

        def read() -> None:
            result['line'] = self._process.stdout.readline()

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        reader.join(timeout)
        if reader.is_alive():
            self.close(kill=True)
            raise self._error(f'{self.label} did not answer in {timeout}s.')
        if not result.get('line'):
            raise self._error(f'The {self.label} worker stopped:\n' + '\n'.join(self._stderr))
        return json.loads(result['line'])

    def _await_ready(self, timeout: float) -> dict[str, Any]:
        start = time.perf_counter()
        message = self._read(timeout)
        if not message.get('ready'):
            self.close()
            raise self._error(f'Could not load the {self.label} model: {message.get("error")}\n'
                              f'{message.get("traceback", "")}')
        LOG.info('%s ready in %.1fs', self.label, time.perf_counter() - start)
        return message

    @property
    def alive(self) -> bool:
        return self._process.poll() is None

    def call(self, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        """Sends a request and returns the response (without its ``id``)."""
        with self._lock:
            if not self.alive:
                raise self._error(f'The {self.label} worker is not running:\n'
                                  + '\n'.join(self._stderr))
            request_id = next(self._ids)
            self._process.stdin.write(json.dumps({'id': request_id, **payload}) + '\n')
            self._process.stdin.flush()
            message = self._read(timeout)
        if 'error' in message:
            raise self._error(f'{message.get("type")}: {message["error"]}')
        if message.get('id') != request_id:
            raise self._error(f'Unexpected answer from the {self.label} worker.')
        return message

    def close(self, kill: bool = False) -> None:
        """Stops the process: asks it to finish (closing its input), or kills it."""
        process = getattr(self, '_process', None)
        if process is None or process.poll() is not None:
            return
        try:
            if kill:
                raise TimeoutError
            process.stdin.close()
            process.wait(timeout=10)
        except Exception:
            process.kill()
            process.wait()

    def __del__(self) -> None:
        self.close()
