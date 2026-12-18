# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Settings for the curation server.

Non-secret settings load from config.yaml next to this file, and an environment variable of the same
name always wins. Secrets are read from the environment only.
"""

import os
import re
from pathlib import Path
from typing import Any

import yaml
from psycopg.conninfo import make_conninfo

_CONFIG_PATH = Path(__file__).parent / "config.yaml"
_yaml_config: dict[str, Any] = {}
if _CONFIG_PATH.exists():
    _loaded = yaml.safe_load(_CONFIG_PATH.read_text())
    if isinstance(_loaded, dict):
        _yaml_config = _loaded

_TENANT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _get(key: str, default: str = "") -> str:
    if key in os.environ:
        return os.environ[key]
    value = _yaml_config.get(key, default)
    return "" if value is None else str(value)


def _positive_int(key: str, default: str) -> int:
    value = int(_get(key, default))
    if value < 1:
        raise ValueError(f"{key} must be at least 1, got {value}")
    return value


def _positive_float(key: str, default: str) -> float:
    value = float(_get(key, default))
    if value <= 0:
        raise ValueError(f"{key} must be greater than 0, got {value}")
    return value


def _tenant(key: str, default: str) -> str:
    value = _get(key, default)
    if not _TENANT_PATTERN.match(value):
        raise ValueError(f"{key} must match {_TENANT_PATTERN.pattern}, got {value!r}")
    return value


def _http_names(key: str) -> tuple[str, ...]:
    """A comma-separated list of Host names or browser origins; empty is none. An empty entry or a bare
    `*` is refused: either is a typo or a wish to switch the check off, and neither should do so silently."""
    raw = _get(key)
    if not raw.strip():
        return ()
    entries = tuple(entry.strip() for entry in raw.split(","))
    if not all(entries) or "*" in entries:
        raise ValueError(f"{key} must be a comma-separated list with no empty or `*` entry; got {raw!r}")
    return tuple(dict.fromkeys(entries))


# The DNS-rebinding defense: FastMCP's Host/Origin guard, in strict mode on every route. A request is
# answered only when its Host names a loopback address, this machine's own hostname (the Compose service
# name another container dials), the address the connection arrived on, or an entry here. Entries match
# by name, whatever the port, so a remapped host port needs no entry; `name:port` is accepted and the
# port ignored.
HTTP_ALLOWED_HOSTS = _http_names("CURATION_MCP_HTTP_ALLOWED_HOSTS")
# Browser origins, exact (`http://host:port`). Empty, the default, answers only a request with no Origin
# (every server-side client), one from the same origin, or a loopback page calling a loopback name.
HTTP_ALLOWED_ORIGINS = _http_names("CURATION_MCP_HTTP_ALLOWED_ORIGINS")

MEDIA_MCP_URL = _get("MEDIA_MCP_URL", "http://localhost:8765/mcp")
SEARCH_MCP_URL = _get("SEARCH_MCP_URL", "http://localhost:8000/mcp")

# The tenant every job runs under when the caller names none. It must equal search's DEFAULT_TENANT,
# or moments a job indexed are not found by a search that names no tenant. Compose sets it from
# media-processing's MEDIA_MCP_TENANT_ID, and search reads its own DEFAULT_TENANT, so a deployment
# keeps the two equal.
DEFAULT_TENANT = _tenant("CURATION_DEFAULT_TENANT", "local")

PG_HOST = _get("PGHOST", "localhost")
PG_PORT = int(_get("PGPORT", "5432"))
PG_DATABASE = _get("PGDATABASE", "agentdb")
PG_USER = _get("PGUSER", "agentuser")
PG_PASSWORD = os.environ.get("CURATION_PG_PASSWORD", os.environ.get("PGPASSWORD", ""))
PG_POOL_MIN_SIZE = _positive_int("CURATION_PG_POOL_MIN_SIZE", "1")
PG_POOL_MAX_SIZE = _positive_int("CURATION_PG_POOL_MAX_SIZE", "5")
PG_STATEMENT_TIMEOUT_S = _positive_float("CURATION_PG_STATEMENT_TIMEOUT_S", "30")

# How many jobs one replica runs at once. media-processing transcribes one piece at a time and its
# captioning model is the slowest stage, so more than one job per replica mostly queues upstream.
MAX_CONCURRENT_JOBS = _positive_int("CURATION_MAX_CONCURRENT_JOBS", "1")
POLL_INTERVAL_S = _positive_float("CURATION_POLL_INTERVAL_S", "2")
# A running job whose lease lapses is taken over by another worker, or by this one after a restart,
# and resumed from its last completed unit. The lease is renewed at a third of its length.
LEASE_S = _positive_float("CURATION_LEASE_S", "120")

# Attempts per upstream call that fails with retryable=true, such as a capacity refusal. Each attempt
# uses its own idempotency key, because upstream replays a recorded failure under an unchanged key.
UPSTREAM_ATTEMPTS = _positive_int("CURATION_UPSTREAM_ATTEMPTS", "3")
UPSTREAM_RETRY_BACKOFF_S = _positive_float("CURATION_UPSTREAM_RETRY_BACKOFF_S", "5")
# Added to each upstream tool's own deadline to bound the MCP call, so the upstream deadline, which
# reports a structured error, always fires first.
UPSTREAM_CALL_MARGIN_S = _positive_float("CURATION_UPSTREAM_CALL_MARGIN_S", "30")
INDEX_CALL_TIMEOUT_S = _positive_float("CURATION_INDEX_CALL_TIMEOUT_S", "300")
# How long asking media-processing which tools it offers may take: start_curation waits for it, and a job asks
# again when it starts. Past it the answer is unknown, and the plan runs as given.
TOOL_LIST_TIMEOUT_S = 10.0

# Writes one JSON line per upstream call to stderr (see calllog.py). Off unless set to 1.
CALL_LOG = _get("CURATION_CALL_LOG", "0") == "1"

# How many failures a job keeps in full; later ones are counted only.
MAX_RECORDED_ERRORS = _positive_int("CURATION_MAX_RECORDED_ERRORS", "20")


def pg_dsn() -> str:
    return make_conninfo(
        host=PG_HOST,
        port=PG_PORT,
        dbname=PG_DATABASE,
        user=PG_USER,
        password=PG_PASSWORD,
        application_name="media-curation",
    )
