# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Test doubles for the two things outside this process: Postgres and the LiteLLM gateway.

Both are replaced rather than reached, so these tests need no database and no network. That is not
only for speed: a double lets a test assert on what the server *sent* - the SQL parameters, the
documents handed to the reranker, the text handed to the embedder - which a live dependency would
swallow. What the SQL itself does is not knowable here and is not claimed to be; that is verified
against real Postgres separately.

Imported as a plain module (pytest puts this directory on sys.path, since it has no __init__.py).
"""

from contextlib import asynccontextmanager

import httpx
from psycopg.types.range import Range

from search import search_server
from search.fuse import PreparedBundle


def handler(tool):
    """The coroutine function behind an @mcp.tool decorator. The decorator returns the function it
    decorates, so this is the identity; tests name it to say that they call the handler directly,
    the advertised schema around it being what the contract tests cover.
    """
    return tool


def time_span(start_ns: int, end_ns: int) -> Range:
    """A fusion_chunk.time_span value as psycopg hands it back: the real Range type, so a test
    exercises the same .lower/.upper unpacking the server does rather than a stand-in that happens to
    have those attributes."""
    return Range(start_ns, end_ns, "[)")


class _Column:
    """One entry of psycopg's cursor.description. The server reads only `.name`, to zip column names
    onto result tuples."""

    def __init__(self, name: str) -> None:
        self.name = name


class FakeCursor:
    def __init__(self, connection: "FakeConnection") -> None:
        self._connection = connection
        self.description: list[_Column] | None = None
        self._rows: list[tuple] = []
        self.rowcount = -1

    async def __aenter__(self) -> "FakeCursor":
        return self

    async def __aexit__(self, *exc_info) -> bool:
        return False

    async def execute(self, sql: str, params: dict | None = None) -> None:
        self._connection.executed.append((sql, params))
        if self._connection.fail_on_execute is not None:
            raise self._connection.fail_on_execute
        # A session GUC (e.g. SET LOCAL hnsw.ef_search - search.py sets this per query before the
        # ANN scan) has no result set and nothing downstream ever calls fetchall()/fetchone()
        # after it, so it doesn't consume a canned result the way a real SELECT/INSERT does.
        if sql.strip().upper().startswith("SET "):
            return
        if not self._connection.results:
            raise AssertionError(f"the code under test ran a query this test left no result for:\n{sql}")
        columns, rows = self._connection.results.pop(0)
        self.description = [_Column(name) for name in columns]
        self._rows = list(rows)
        self.rowcount = len(self._rows)

    async def fetchall(self) -> list[tuple]:
        return list(self._rows)

    async def fetchone(self) -> tuple | None:
        return self._rows[0] if self._rows else None


class FakeConnection:
    """A psycopg connection stub that replays canned results in query order.

    Each positional argument is one query's result as (column_names, rows) - the pair a real cursor
    exposes as description + fetchall. Queries are answered in the order the code runs them, and an
    unanswered query fails the test rather than returning silently empty, so a change in how many
    queries a path issues cannot pass unnoticed.
    """

    def __init__(self, *results: tuple[tuple[str, ...], list[tuple]], fail_on_execute: Exception | None = None) -> None:
        self.results = list(results)
        self.fail_on_execute = fail_on_execute
        self.executed: list[tuple[str, dict | None]] = []
        self.commits = 0
        self.rollbacks = 0
        self.closes = 0

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    async def commit(self) -> None:
        self.commits += 1

    async def rollback(self) -> None:
        self.rollbacks += 1

    async def close(self) -> None:
        self.closes += 1

    def params_of(self, index: int) -> dict:
        """The parameters the index-th query was run with, for asserting a filter reached SQL."""
        return self.executed[index][1] or {}


def fake_acquire(get_connection):
    """A double for db.acquire(): each call is an async context manager yielding
    get_connection()'s result. get_connection is typically `lambda: connection` for a fixed
    FakeConnection, or a callable a test uses to count/vary acquisitions."""

    @asynccontextmanager
    async def _acquire(timeout=None):
        yield get_connection()

    return _acquire


def fake_fusion(monkeypatch, fuse, content_id: str | None = None) -> None:
    """Stand `fuse(bundle)` in for index_chunk's fusion. Each bundle is keyed by its "at" value, so
    every outcome `fuse` raises names that key, as one decided after validation does; a bundle
    without one fails before a key exists, as one that never validated does."""
    monkeypatch.setattr(
        search_server,
        "prepare_bundle",
        lambda bundle: PreparedBundle("frame", bundle, content_id, bundle["at"]),  # pyright: ignore[reportArgumentType]
    )
    monkeypatch.setattr(search_server, "fuse_prepared", lambda prepared: fuse(prepared.bundle))


class ConnectionLedger:
    """A db.acquire() double that records connection *lifetime*, not just that a connection was used.

    How long a pooled connection is held is what decides how many requests the pool can serve at
    once, so it is a behavior worth asserting on rather than reading for: a step that runs while a
    connection is checked out is a step every other in-flight request waits behind. The ledger counts
    checkouts, tracks how many were open simultaneously, and lets a test note what ran at which depth.
    """

    def __init__(self) -> None:
        self.checkouts = 0
        self.open = 0
        self.max_open = 0
        self.phases: list[tuple[str, int]] = []

    def record(self, phase: str) -> None:
        """Note that `phase` ran, with how many connections were checked out at the time."""
        self.phases.append((phase, self.open))

    def held_during(self, phase: str) -> int:
        return next(open_count for name, open_count in self.phases if name == phase)

    def acquire(self, get_connection):
        if not callable(get_connection):
            connection = get_connection

            def fixed_connection():
                return connection

            get_connection = fixed_connection

        @asynccontextmanager
        async def _acquire(timeout=None):
            self.checkouts += 1
            self.open += 1
            self.max_open = max(self.max_open, self.open)
            try:
                yield get_connection()
            finally:
                self.open -= 1

        return _acquire


class FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(f"status {self.status_code}", request=None, response=self)  # pyright: ignore[reportArgumentType]

    def json(self) -> dict:
        return self._payload


class FakeGateway:
    """Stands in for httpx.AsyncClient, for the embedding and rerank calls.

    Instantiating it returns the same object, so a test can patch `httpx.AsyncClient` with an
    instance and still read back the requests the server made. Pass `error` to make the call raise.
    Pass `responses` instead of `payload` to answer a sequence of calls differently - each entry is
    (status_code, payload) - repeating the last entry once the sequence is exhausted.
    """

    def __init__(
        self,
        payload: dict | None = None,
        error: Exception | None = None,
        responses: list[tuple[int, dict]] | None = None,
    ) -> None:
        self.payload = payload or {}
        self.error = error
        self._responses = list(responses) if responses is not None else None
        self.requests: list[dict] = []

    def __call__(self, *args, **kwargs) -> "FakeGateway":
        return self

    async def __aenter__(self) -> "FakeGateway":
        return self

    async def __aexit__(self, *exc_info) -> bool:
        return False

    async def post(self, url, headers=None, json=None, timeout=None) -> FakeResponse:
        self.requests.append({"url": url, "headers": headers or {}, "json": json or {}, "timeout": timeout})
        if self.error is not None:
            raise self.error
        if self._responses is not None:
            status_code, payload = self._responses[0]
            if len(self._responses) > 1:
                self._responses.pop(0)
            return FakeResponse(payload, status_code=status_code)
        return FakeResponse(self.payload)

    @property
    def request(self) -> dict:
        """The single request made, for the common case of asserting on one call."""
        assert len(self.requests) == 1, f"expected exactly one gateway call, got {len(self.requests)}"
        return self.requests[0]
