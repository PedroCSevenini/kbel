# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""Errors raised by the API services, each with its HTTP status."""


class APIError(Exception):
    """An error answered as ``{"detail": ...}`` with `status_code`."""

    status_code: int = 500

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class NotFoundError(APIError):
    """A pipeline or component that does not exist."""

    status_code = 404


class InvalidRequestError(APIError):
    """A request that cannot be served as given (bad options, missing parts)."""

    status_code = 422


class MissingDependencyError(APIError):
    """A component whose optional dependencies are not installed on the server."""

    status_code = 501
