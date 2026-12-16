# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The scenario plugin, run through pytester: required services, cleanup, markers, collection."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from maif_tests.config import SERVICES, url_env
from maif_tests.media import LOCK_NAME, Workspace

SCENARIOS = Path(__file__).resolve().parents[2] / "scenarios"


class _Healthy(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # pylint: disable=redefined-builtin
        del format, args

    def do_GET(self) -> None:  # noqa: N802  # pylint: disable=invalid-name
        self.send_response(200 if self.path == "/health" else 404)
        self.send_header("Content-Length", "0")
        self.end_headers()


@pytest.fixture(name="maif_env")
def maif_env_fixture(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[str]:
    """Every service unreachable except media-curation; Docker unreachable. Yields the healthy URL."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Healthy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    healthy = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setenv("MAIF_CHECKOUT", str(tmp_path / "checkout"))
    monkeypatch.setenv("DOCKER_HOST", f"unix://{tmp_path}/no-docker.sock")
    for name in SERVICES:
        monkeypatch.setenv(url_env(name), "http://127.0.0.1:9")
    monkeypatch.setenv(url_env("media-curation"), healthy)
    yield healthy
    server.shutdown()


def _run(pytester: pytest.Pytester, *args: str) -> pytest.RunResult:
    return pytester.runpytest("-p", "maif_tests.plugin", "--strict-markers", "-p", "no:cacheprovider", *args)


def test_unavailable_service_fails_with_a_fix(pytester: pytest.Pytester, maif_env: str) -> None:
    pytester.makepyfile(
        f"""
        def test_down(stack):
            stack.require("media-processing")

        def test_down_through_mcp(mcp):
            mcp.search.list_tools()

        def test_up(stack):
            assert stack.require("media-curation").url == {maif_env!r}
        """
    )
    result = _run(pytester)
    result.assert_outcomes(passed=1, failed=2)
    result.stdout.fnmatch_lines(
        [
            "*required service media-processing is not available: http://127.0.0.1:9/health is unreachable*",
            "*fix: start it with ./installation.sh, or point MAIF_MEDIA_PROCESSING_URL at it*",
            "*required service video-curation-search is not available*",
        ]
    )
    result.stdout.fnmatch_lines(["*container logs*", "unavailable: *"])


def test_cleanup_runs_lifo_on_failure_and_reports_leftovers(pytester: pytest.Pytester, maif_env: str) -> None:
    del maif_env
    pytester.makepyfile(
        """
        ORDER = []

        def test_fails(cleanup):
            cleanup.add("first", lambda: ORDER.append(1))
            cleanup.add("second", lambda: ORDER.append(2))
            assert False

        def test_order():
            assert ORDER == [2, 1]

        def test_leftover(cleanup):
            def boom():
                raise RuntimeError("index entry stuck")
            cleanup.add("delete_content x", boom)
        """
    )
    result = _run(pytester)
    result.assert_outcomes(passed=2, failed=1, errors=1)
    result.stdout.fnmatch_lines(["*cleanup failed, leftovers remain: delete_content x: RuntimeError: index entry*"])

    kept = _run(pytester, "--maif-keep", "-k", "test_leftover")
    kept.assert_outcomes(passed=1)


def test_workspace_releases_stack_lock_even_with_maif_keep(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, maif_env: str
) -> None:
    del maif_env
    inputs = tmp_path / "ws" / "inputs"
    inputs.mkdir(parents=True)
    monkeypatch.setenv("MAIF_WORKSPACE_DIR", str(tmp_path / "ws"))
    pytester.makepyfile("def test_uses_workspace(workspace):\n    assert workspace is not None\n")
    _run(pytester, "--maif-keep").assert_outcomes(passed=1)
    assert (inputs / LOCK_NAME).exists()
    with Workspace(inputs, "after").lock(0):
        pass


def test_markers_are_registered_and_strict(pytester: pytest.Pytester, maif_env: str) -> None:
    del maif_env
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.smoke
        @pytest.mark.curation
        @pytest.mark.agent
        @pytest.mark.slow
        @pytest.mark.quality
        def test_known():
            pass

        @pytest.mark.requires("langflow")
        def test_unknown():
            pass
        """
    )
    result = _run(pytester)
    result.stdout.fnmatch_lines(["*'requires' not found in `markers` configuration option*"])
    assert result.ret == pytest.ExitCode.INTERRUPTED


def test_report_header_names_the_configuration(pytester: pytest.Pytester, maif_env: str) -> None:
    del maif_env
    pytester.makepyfile("def test_nothing():\n    pass\n")
    _run(pytester).stdout.fnmatch_lines(["maif: run *", "maif: media-curation http://127.0.0.1:*"])


def test_the_real_scenarios_collect(pytester: pytest.Pytester, maif_env: str) -> None:
    del maif_env
    result = pytester.runpytest("--collect-only", "-q", "-p", "no:cacheprovider", str(SCENARIOS / "e2e"))
    assert result.ret == pytest.ExitCode.OK, result.stdout.str()
    collected = [line for line in result.outlines if "::" in line]
    assert len(collected) >= 15, collected
    smoke = pytester.runpytest("--collect-only", "-q", "-m", "smoke", "-p", "no:cacheprovider", str(SCENARIOS / "e2e"))
    assert all("test_curation" not in line and "test_agent" not in line for line in smoke.outlines)


def test_a_broken_docker_client_never_breaks_a_failure_report(pytester: pytest.Pytester, maif_env: str) -> None:
    """Container logs are diagnostics: any error collecting them is reported, not raised as an INTERNALERROR.

    A raw ``httpcore`` error reaches here when pytester's ``sys.modules`` restore re-imports httpcore's lazily
    loaded modules, so httpx no longer recognises the new exception classes and cannot wrap them.
    """
    del maif_env
    pytester.makeconftest(
        """
        import httpcore
        import maif_tests.plugin

        def _broken(*args, **kwargs):
            raise httpcore.ConnectError("[Errno 2] No such file or directory")
            yield

        maif_tests.plugin.container_logs = _broken
        """
    )
    pytester.makepyfile("def test_fails():\n    assert False\n")
    result = _run(pytester)
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*container logs*", "unavailable: ConnectError: *"])
