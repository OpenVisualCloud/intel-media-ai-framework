# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Errors a tool raises on purpose, whose message is written for the caller.

The server masks every other exception's text (``mask_error_details=True``): a database, gateway or
library error can name hosts, tables, paths or values, so the caller gets only the tool's name. These
classes derive from ``ToolError``, which FastMCP passes through unmasked, and from the built-in type
the code raised before, so callers inside this package that catch ``ValueError`` or ``TimeoutError``
keep working.
"""

from fastmcp.exceptions import ToolError


class InvalidRequest(ToolError, ValueError):
    """A combination of arguments the tool refuses, with what to change."""


class BudgetExceeded(ToolError, TimeoutError):
    """A read tool's whole call ran past its own time budget."""
