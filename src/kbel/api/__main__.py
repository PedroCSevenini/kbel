# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""Starts the API server: ``kbel-api`` or ``python -m kbel.api``."""

import argparse
import dataclasses
import logging

from kbel.api.settings import Settings


def main(argv: list[str] | None = None) -> None:
    try:
        import uvicorn
    except ImportError as e:
        raise SystemExit("The API needs its extra: pip install 'kbel[api]'") from e

    from kbel.api.app import create_app

    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog='kbel-api', description='KBEL HTTP API server.')
    parser.add_argument('--host', default=settings.host,
                        help=f'interface to listen on (default: {settings.host})')
    parser.add_argument('--port', type=int, default=settings.port,
                        help=f'port to listen on (default: {settings.port})')
    parser.add_argument('--log-level', default=settings.log_level,
                        choices=['critical', 'error', 'warning', 'info', 'debug'])
    args = parser.parse_args(argv)
    settings = dataclasses.replace(settings, host=args.host, port=args.port,
                                   log_level=args.log_level)

    logging.basicConfig(level=settings.log_level.upper(),
                        format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port,
                log_level=settings.log_level)


if __name__ == '__main__':
    main()
