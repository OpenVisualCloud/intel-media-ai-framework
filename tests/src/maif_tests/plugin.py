# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""pytest plugin for MAIF scenarios: fixtures, markers, cleanup, and logs on failure.

A scenario declares what it needs by requesting fixtures. A fixture whose service is down or not
configured fails the test with the reason and a fix instead of skipping it, so a missing requirement
cannot pass unnoticed. Choose what to run explicitly with ``-m``/``-k``.
"""

from __future__ import annotations

import functools
import secrets
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from maif_tests.clients import DemoUi, Langflow, McpClient, container_logs, http, redact
from maif_tests.config import REPO_ROOT, Service, StackConfig
from maif_tests.media import STAGED_PREFIX, MediaFixture, StagedInput, Workspace, load_fixture
from maif_tests.wait import timeout_scale

MARKERS = {
    "smoke": "fast checks of stack health, MCP contracts and media processing",
    "curation": "curation, indexing, search, evidence and deletion journey",
    "agent": "Langflow agent journey through the demo UI",
    "slow": "takes more than a few seconds (model inference or curation)",
    "quality": "expectations on model output; deselect with -m 'not quality'",
    "security": "checks a control named in docs/threat_model.md",
}
_RUN_ID = pytest.StashKey[str]()
_STARTED = pytest.StashKey[float]()
_CONFIG = pytest.StashKey[StackConfig]()
# How long a run waits for another run using the same stack to finish.
STACK_LOCK_TIMEOUT_S = 900.0


class Stack:
    """The stack under test: its configuration, plus each service health-checked once on first use."""

    def __init__(self, config: StackConfig) -> None:
        self.config = config
        self._problems: dict[str, str | None] = {}

    def require(self, name: str) -> Service:
        """Return ``name``'s service, or fail the calling test when it does not answer its health check."""
        service = self.config.services[name]
        if name not in self._problems:
            self._problems[name] = _health_problem(service)
        problem = self._problems[name]
        if problem is not None:
            pytest.fail(
                f"required service {name} is not available: {problem}\n"
                f"fix: start it with ./installation.sh, or point {service.override_env} at it",
                pytrace=False,
            )
        return service


def _health_problem(service: Service) -> str | None:
    url = f"{service.url}{service.health_path}"
    try:
        with http("", 5.0) as client:
            code = client.get(url).status_code
    except httpx.HTTPError as exc:
        return f"{url} is unreachable ({type(exc).__name__})"
    return None if code == 200 else f"{url} answered HTTP {code}"


class McpServers:
    """The three MCP servers. Each is health-checked when a test first uses it."""

    def __init__(self, stack: Stack) -> None:
        self._stack = stack

    def _client(self, name: str) -> McpClient:
        return McpClient(self._stack.require(name).mcp_url)

    @functools.cached_property
    def processing(self) -> McpClient:
        return self._client("media-processing")

    @functools.cached_property
    def curation(self) -> McpClient:
        return self._client("media-curation")

    @functools.cached_property
    def search(self) -> McpClient:
        return self._client("video-curation-search")


class Cleanup:
    """LIFO cleanup callbacks. They run even when the test fails; a failing callback is a teardown error."""

    def __init__(self, keep: bool) -> None:
        self._keep = keep
        self._callbacks: list[tuple[str, Callable[[], Any]]] = []

    def add(self, label: str, fn: Callable[[], Any]) -> None:
        self._callbacks.append((label, fn))

    def run(self) -> None:
        errors: list[str] = []
        while self._callbacks:
            label, fn = self._callbacks.pop()
            if self._keep:
                continue
            try:
                fn()
            except Exception as exc:  # pylint: disable=broad-exception-caught  # report every leftover
                errors.append(f"{label}: {type(exc).__name__}: {exc}")
        if errors:
            raise AssertionError("cleanup failed, leftovers remain: " + "; ".join(errors))


class Staging:
    """Stages media fixtures into media-processing's workspace and registers their removal."""

    def __init__(self, workspace: Workspace, mcp: McpServers) -> None:
        self._workspace = workspace
        self._mcp = mcp

    def stage(self, fixture: MediaFixture, cleanup: Cleanup) -> StagedInput:
        staged = self._workspace.stage(fixture, self._mcp.processing)
        cleanup.add(f"remove workspace input {staged.name}", lambda: self._workspace.remove(staged))
        return staged


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.getgroup("maif").addoption(
        "--maif-keep", action="store_true", help="skip cleanup: leave staged inputs, index entries and sessions"
    )


def pytest_configure(config: pytest.Config) -> None:
    for name, help_text in MARKERS.items():
        config.addinivalue_line("markers", f"{name}: {help_text}")
    # One run id per process, so each xdist worker has a tenant and file prefix of its own.
    config.stash[_RUN_ID] = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(4)}"
    config.stash[_CONFIG] = StackConfig.load()


def pytest_report_header(config: pytest.Config) -> list[str]:
    cfg = config.stash[_CONFIG]
    lines = [f"maif: run {config.stash[_RUN_ID]}, checkout {cfg.checkout}, workspace {cfg.workspace_inputs}"]
    lines += [f"maif: {s.name} {s.url}" for s in cfg.services.values()]
    return lines


def pytest_runtest_setup(item: pytest.Item) -> None:
    item.stash[_STARTED] = time.time()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[Any]) -> Iterator[None]:
    del call
    outcome = yield
    report: pytest.TestReport = outcome.get_result()
    if report.failed and report.when in ("setup", "call"):
        cfg = item.config.stash[_CONFIG]
        try:
            for name, text in container_logs(cfg.checkout, item.stash.get(_STARTED, time.time() - 60)):
                report.sections.append((f"container logs: {name}", redact(text, cfg.secrets)))
        except Exception as exc:  # pylint: disable=broad-exception-caught  # diagnostics never break a report
            report.sections.append(("container logs", f"unavailable: {type(exc).__name__}: {exc}"))


def _cleanup(request: pytest.FixtureRequest) -> Iterator[Cleanup]:
    cleanup = Cleanup(keep=bool(request.config.getoption("--maif-keep")))
    try:
        yield cleanup
    finally:
        cleanup.run()


@pytest.fixture(scope="session", name="stack")
def stack_fixture(request: pytest.FixtureRequest) -> Stack:
    return Stack(request.config.stash[_CONFIG])


@pytest.fixture(scope="session", name="mcp")
def mcp_fixture(stack: Stack) -> McpServers:
    return McpServers(stack)


@pytest.fixture(scope="session", name="tenant")
def tenant_fixture(request: pytest.FixtureRequest) -> str:
    """A tenant of this run only, so MCP-level scenarios never see or touch anyone else's content."""
    return f"{STAGED_PREFIX}{request.config.stash[_RUN_ID]}"


@pytest.fixture(scope="session", name="media")
def media_fixture() -> Callable[[str], MediaFixture]:
    """``media(name)`` loads a fixture of this checkout (versioned with the scenarios), checked against its manifest."""
    return functools.partial(load_fixture, REPO_ROOT)


@pytest.fixture(scope="session", name="workspace")
def workspace_fixture(request: pytest.FixtureRequest, stack: Stack, mcp: McpServers) -> Iterator[Staging]:
    """This run's view of the workspace: holds the stack lock, then sweeps earlier runs' leftovers."""
    workspace = Workspace(stack.config.workspace_inputs, request.config.stash[_RUN_ID])
    workspace.check()
    with workspace.lock(STACK_LOCK_TIMEOUT_S * timeout_scale()):
        workspace.sweep()
        yield Staging(workspace, mcp)


@pytest.fixture(name="cleanup")
def cleanup_fixture(request: pytest.FixtureRequest) -> Iterator[Cleanup]:
    yield from _cleanup(request)


@pytest.fixture(scope="module", name="module_cleanup")
def module_cleanup_fixture(request: pytest.FixtureRequest) -> Iterator[Cleanup]:
    """Like ``cleanup``, for module-scoped fixtures that several tests share."""
    yield from _cleanup(request)


@pytest.fixture(scope="session", name="langflow")
def langflow_fixture(stack: Stack) -> Langflow:
    client = Langflow(stack.require("langflow").url, stack.config.langflow_api_key)
    try:
        client.login()
    except RuntimeError as exc:
        pytest.fail(str(exc), pytrace=False)
    return client


@pytest.fixture(scope="session", name="agent")
def agent_fixture(stack: Stack) -> DemoUi:
    return DemoUi(stack.require("demo-ui").url, password=stack.config.demo_password)
