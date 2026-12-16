# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from threading import Event
from types import ModuleType, SimpleNamespace

import anyio
import pytest
from anyio import to_thread

from media_mcp.pipelines import gst_discover
from media_mcp.pipelines.discover import DiscoveredMedia, MediaDiscoveryError
from media_mcp.pipelines.gst_discover import (
    GstPbutilsMediaDiscoverer,
    reported_or_unknown,
)


@pytest.mark.parametrize(
    ("reported", "expected"),
    [
        pytest.param(48_000, 48_000, id="a-reported-sample-rate"),
        pytest.param(127_872, 127_872, id="a-reported-audio-bitrate"),
        pytest.param(500_432, 500_432, id="a-reported-video-bitrate"),
        pytest.param(1, 1, id="the-smallest-usable-value"),
        pytest.param(0, None, id="unreported-is-null-not-zero"),
        pytest.param(-1, None, id="a-negative-value-is-not-a-measurement"),
    ],
)
def test_an_unreported_measurement_is_null_rather_than_zero(reported: int, expected: int | None) -> None:
    """`GstPbutils` reports an absent channel count, sample rate, or bitrate as `0`.

    A missing rate is not a rate: a caller cannot tell `0` from a measurement, so it must reach
    the contract as null and let downstream policy refuse rather than assume a default.

    The helper serves audio and video alike — the video bitrate it now maps is what a frame-exact
    `clip_video` re-encode matches, and a `0` there must refuse the request rather than become a
    bitrate nobody chose.
    """

    assert reported_or_unknown(reported) == expected


@pytest.mark.anyio
async def test_discovery_cancellation_waits_for_native_worker_cleanup(
    monkeypatch,
    tmp_path,
) -> None:
    worker_started = Event()
    worker_release = Event()
    discoverer = GstPbutilsMediaDiscoverer()

    def controlled_discovery(*args) -> DiscoveredMedia:
        worker_started.set()
        assert worker_release.wait(timeout=5)
        return DiscoveredMedia(
            container="video/quicktime",
            duration_ns=1,
            seekable=True,
            video_streams=(),
            audio_streams=(),
        )

    monkeypatch.setattr(discoverer, "_discover_sync", controlled_discovery)
    scope_ready = anyio.Event()
    returned = anyio.Event()
    cancel_scope: anyio.CancelScope | None = None
    returned_before_worker_cleanup: bool | None = None

    async def run_discovery() -> None:
        nonlocal cancel_scope
        with anyio.CancelScope() as scope:
            cancel_scope = scope
            scope_ready.set()
            await discoverer.discover(tmp_path / "source.mp4", 10)
        returned.set()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_discovery)
        await scope_ready.wait()
        await to_thread.run_sync(worker_started.wait)
        assert cancel_scope is not None
        cancel_scope.cancel()
        await anyio.lowlevel.checkpoint()
        returned_before_worker_cleanup = returned.is_set()
        worker_release.set()
        await returned.wait()

    assert returned_before_worker_cleanup is False


class _GLibError(Exception):
    """The fake toolkit's `GLib.Error`: what PyGObject raises when a native constructor fails."""


class _UnbuildableDiscoverer:
    @staticmethod
    def new(_timeout_ns: int) -> None:
        raise _GLibError("gst-core-error-quark: the discoverer could not be created (1)")


def _install_a_toolkit_that_cannot_build_the_discoverer(monkeypatch) -> None:
    """Substitute the native bindings the worker body imports, with a discoverer that fails to build.

    The adapter imports them inside that body precisely so a bare host can put something else there,
    and it initializes the toolkit through `initialize_gst`, which is replaced for the same reason.
    """
    gi = ModuleType("gi")
    gi.require_version = lambda *_: None  # type: ignore[attr-defined]
    repository = ModuleType("gi.repository")
    repository.GLib = SimpleNamespace(Error=_GLibError)  # type: ignore[attr-defined]
    repository.Gst = SimpleNamespace(SECOND=1_000_000_000)  # type: ignore[attr-defined]
    repository.GstPbutils = SimpleNamespace(Discoverer=_UnbuildableDiscoverer)  # type: ignore[attr-defined]
    gi.repository = repository  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gi", gi)
    monkeypatch.setitem(sys.modules, "gi.repository", repository)
    monkeypatch.setattr(gst_discover, "initialize_gst", lambda: None)


@pytest.mark.anyio
async def test_a_discoverer_that_cannot_be_built_is_a_registered_failure(monkeypatch, tmp_path) -> None:
    """`GstPbutils.Discoverer.new` raises `GLib.Error` when it fails, and that must not escape raw.

    It was seen when concurrent first `Gst.init` calls raced. That trigger is gone, but any other
    failure to build the discoverer would reach the probe shell as an exception it does not map, and
    the caller would get no registered code. The media adapters report a pipeline they cannot build
    as `MEDIA_CORRUPT`, not retryable, and discovery follows them.
    """

    _install_a_toolkit_that_cannot_build_the_discoverer(monkeypatch)

    with pytest.raises(MediaDiscoveryError) as raised:
        await GstPbutilsMediaDiscoverer().discover(tmp_path / "source.mp4", 10)

    assert raised.value.code == "MEDIA_CORRUPT"
    assert raised.value.retryable is False
    assert isinstance(raised.value.__cause__, _GLibError)
