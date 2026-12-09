# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The configured runtime bounds are the ones a client meets, through the real composition root.

`MEDIA_MCP_MEDIA_CAPACITY` decides how many media operations run at once, and the idempotency
settings decide how many terminal results replay. Both are read at the configuration boundary and
wired by `build_server`, so these tests start from an environment mapping and call the server over
the in-process client: a value that parses but never reaches the gate or the store fails here.

`detect_video_events` is the tool driven because `build_server` takes its collaborators as a public
parameter, so a blocking analyzer stands in for GStreamer without patching the composition root, and
the tool is both capacity-gated and idempotent. Every other pipeline-starting tool shares the same
gate instance, which `test_probe_video.py` proves for a probe.
"""

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import anyio
import pytest
from mcp import Client

from media_mcp.composition import build_server, provision_context
from media_mcp.configuration import ServerConfiguration
from media_mcp.contracts.events import DetectVideoEventsResult
from media_mcp.mcp.server import PROTOCOL_VERSION, EventAnalysisDependencies
from media_mcp.pipelines.events import DetectedEvent, EventAnalysis, ObservedFrame

SOURCE_BYTES = b"a finite video"
PROFILE_ID = "capacity-probe-events"
PROFILE_VERSION = 1


@dataclass
class StubProfile:
    """An installed profile, reduced to what the tool needs from one."""

    profile_id: str = PROFILE_ID
    profile_version: int = PROFILE_VERSION
    reducer_id: str = "capacity-probe-reducer-v1"
    event_taxonomy: str = "capacity-probe"
    event_taxonomy_version: int = 1
    analysis_fps: int = 15
    analysis_width: int = 1280
    analysis_height: int = 720
    threshold: float = 0.15
    labels: tuple[str, ...] = ("thing",)
    network_path: Path = Path("/models/network.xml")
    model_proc_path: Path | None = None
    thumbnails_required: bool = False

    def reduce(self, frames: tuple[ObservedFrame, ...]) -> tuple[DetectedEvent, ...]:
        return ()


@dataclass
class HoldingAnalyzer:
    """Holds every analysis until released, and says when `hold_after` of them are running."""

    hold_after: int = 0
    calls: int = 0
    running: anyio.Event = field(default_factory=anyio.Event)
    release: anyio.Event = field(default_factory=anyio.Event)

    async def analyze(self, source_path, profile, start_ns, end_ns, timeout_seconds) -> EventAnalysis:
        self.calls += 1
        if self.hold_after:
            if self.calls == self.hold_after:
                self.running.set()
            await self.release.wait()
        return EventAnalysis(frames=(), bus_outcome="range-complete", pipeline_final_state="NULL")

    async def capture_frame(self, source_path, profile, source_pts_ns, timeout_seconds) -> bytes:
        raise AssertionError("no event was detected, so no thumbnail is captured")


def _server(tmp_path: Path, analyzer: HoldingAnalyzer, **environment: str):
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    (input_root / "source.mp4").write_bytes(SOURCE_BYTES)
    configuration = ServerConfiguration.from_environment(
        {"MEDIA_MCP_WORKSPACE_ROOT": str(workspace_root), **environment}
    )
    # Minted here only so the test can address the workspace; the server would mint the same way.
    context = provision_context(configuration)
    server = build_server(
        configuration,
        EventAnalysisDependencies(profiles={(PROFILE_ID, PROFILE_VERSION): StubProfile()}, analyzer=analyzer),
        execution_context=context,
    )
    return server, context.workspace_handle.workspace_id


def _payload(workspace_id: str, key: str) -> dict:
    return {
        "workspace_id": workspace_id,
        "idempotency_key": key,
        "source": {
            "uri": "workspace://inputs/source.mp4",
            "expected_sha256": sha256(SOURCE_BYTES).hexdigest(),
        },
        "options": {
            "analysis_profile_id": PROFILE_ID,
            "analysis_profile_version": PROFILE_VERSION,
            "source_range": {"start_ns": 0, "end_ns": 2_000_000_000},
        },
    }


async def _call(client: Client, payload: dict) -> DetectVideoEventsResult:
    response = await client.call_tool("detect_video_events", payload)
    assert response.structured_content is not None, response.content
    return DetectVideoEventsResult.model_validate(response.structured_content)


@pytest.mark.security
@pytest.mark.parametrize(("environment", "capacity"), [({}, 1), ({"MEDIA_MCP_MEDIA_CAPACITY": "4"}, 4)])
def test_the_configured_capacity_is_the_admitted_concurrency(
    tmp_path: Path, environment: dict[str, str], capacity: int
) -> None:
    analyzer = HoldingAnalyzer(hold_after=capacity)
    server, workspace_id = _server(tmp_path, analyzer, **environment)
    admitted: list[DetectVideoEventsResult] = []

    async def scenario() -> DetectVideoEventsResult:
        # The whole scenario is bounded, not only the wait for the admitted calls: a gate one slot too
        # wide admits the extra call, which then holds on the analyzer that is released only after it
        # returns. Bounding the wait alone left that case hanging instead of failing.
        refused = None
        with anyio.fail_after(10):
            async with Client(server, mode=PROTOCOL_VERSION) as client:
                async with anyio.create_task_group() as group:

                    async def call_admitted(key: str) -> None:
                        admitted.append(await _call(client, _payload(workspace_id, key)))

                    for index in range(capacity):
                        group.start_soon(call_admitted, f"admitted-{index}")
                    await analyzer.running.wait()
                    refused = await _call(client, _payload(workspace_id, "one-too-many"))
                    analyzer.release.set()
        assert refused is not None
        return refused

    refused = anyio.run(scenario)

    assert refused.status == "error"
    assert refused.error is not None
    assert refused.error.code == "CAPACITY_EXCEEDED"
    assert refused.error.retryable is True
    assert [result.status for result in admitted] == ["ok"] * capacity
    assert analyzer.calls == capacity, "the refused call must not reach the analyzer"


def test_the_configured_record_bound_decides_what_replays(tmp_path: Path) -> None:
    analyzer = HoldingAnalyzer()
    server, workspace_id = _server(tmp_path, analyzer, MEDIA_MCP_IDEMPOTENCY_MAX_RECORDS="1")

    async def scenario() -> list[DetectVideoEventsResult]:
        async with Client(server, mode=PROTOCOL_VERSION) as client:
            return [await _call(client, _payload(workspace_id, key)) for key in ("first", "second", "second", "first")]

    first, second, second_again, first_again = anyio.run(scenario)

    assert second_again.operation_id == second.operation_id, "the retained record replays"
    assert first_again.operation_id != first.operation_id, "the record over the bound was evicted"
    assert analyzer.calls == 3


def test_the_configured_retention_period_decides_what_replays(tmp_path: Path) -> None:
    """A retention of one nanosecond, so the record has expired by the time the next call reserves.

    `build_server` takes no clock, and adding one only for this test would widen the composition
    root's public surface. One nanosecond is not a race: the store reads `time.monotonic`, whose
    resolution here is nanoseconds, and a full in-process MCP round trip separates the completion from
    the next reservation. Nothing sleeps. The record-bound test above is the contrast in which a
    retained record does replay.
    """
    analyzer = HoldingAnalyzer()
    server, workspace_id = _server(tmp_path, analyzer, MEDIA_MCP_IDEMPOTENCY_RETENTION_SECONDS="0.000000001")

    async def scenario() -> list[DetectVideoEventsResult]:
        async with Client(server, mode=PROTOCOL_VERSION) as client:
            return [await _call(client, _payload(workspace_id, "same-key")) for _ in range(2)]

    first, again = anyio.run(scenario)

    assert (first.status, again.status) == ("ok", "ok")
    assert again.operation_id != first.operation_id, "an expired record must not replay"
    assert analyzer.calls == 2
