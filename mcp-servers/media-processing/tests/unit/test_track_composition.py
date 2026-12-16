# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Which deployments get `track_objects`, and with what: the composition decision, on a bare host."""

from pathlib import Path

import anyio
import pytest
from mcp.client import Client

from media_mcp.composition import build_server, tracking_dependencies
from media_mcp.configuration import ConfigurationError, ServerConfiguration
from media_mcp.mcp.server import PROTOCOL_VERSION
from media_mcp.pipelines.gst_tracks import GstTrackingAnalyzer
from media_mcp.pipelines.models import (
    InstalledProfiles,
    ModelProfile,
    ModelProfileResolver,
    profiles_directory,
)


class Override:
    def verify(self):
        raise AssertionError("composition must not verify bytes; the service does, per call")


def _installed(tmp_path: Path, *names: str) -> tuple[InstalledProfiles, dict[str, ModelProfileResolver]]:
    entries, resolvers = [], {}
    for name in names:
        path = profiles_directory() / f"{name}.json"
        resolvers[name] = ModelProfileResolver(manifest_path=path, cache_root=tmp_path)
        entries.append((ModelProfile.model_validate_json(path.read_text(encoding="utf-8")), resolvers[name]))
    return InstalledProfiles(entries), resolvers


def _configuration(tmp_path: Path, **environment: str) -> ServerConfiguration:
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    return ServerConfiguration.from_environment({"MEDIA_MCP_WORKSPACE_ROOT": str(workspace), **environment})


def test_a_pose_and_a_reid_profile_wire_track_objects_with_the_deployment_settings(
    tmp_path: Path,
) -> None:
    installed, resolvers = _installed(tmp_path, "person-pose-v1", "person-reid-v1", "coco-detection-v1")
    configuration = _configuration(
        tmp_path,
        MEDIA_MCP_INFERENCE_THREADS="pose_estimation:8,person_reidentification:4",
        MEDIA_MCP_TRACKING_FEATURE_INTERVAL="2",
    )
    override = Override()

    wired = tracking_dependencies(installed, configuration, override)

    assert wired is not None
    # A detector of another role is not a pose profile, however present its bytes are.
    assert dict(wired.detection_profiles) == {("person-pose-v1", 1): resolvers["person-pose-v1"]}
    assert dict(wired.reid_profiles) == {("person-reid-v1", 1): resolvers["person-reid-v1"]}
    assert isinstance(wired.analyzer, GstTrackingAnalyzer)
    assert wired.analyzer.inference_threads.for_role("pose_estimation") == 8  # pylint: disable=no-member  # narrowed by the isinstance above
    assert wired.analyzer.inference_threads.for_role("person_reidentification") == 4  # pylint: disable=no-member  # narrowed by the isinstance above
    assert wired.feature_interval == 2
    assert wired.reid_override is override


@pytest.mark.parametrize("present", [(), ("person-pose-v1",), ("person-reid-v1",)])
def test_without_both_roles_installed_there_is_no_track_objects(tmp_path: Path, present: tuple[str, ...]) -> None:
    installed, _ = _installed(tmp_path, *present)

    assert tracking_dependencies(installed, _configuration(tmp_path)) is None


def test_an_override_with_nothing_installed_to_override_stops_startup(tmp_path: Path) -> None:
    installed, _ = _installed(tmp_path, "person-pose-v1")

    with pytest.raises(ConfigurationError, match="re-identification override"):
        tracking_dependencies(installed, _configuration(tmp_path), Override())


def _install(cache_root: Path, profile_id: str) -> None:
    """Every file of a committed profile at its recorded size, sparse: presence is what startup sees."""
    committed = ModelProfile.model_validate_json((profiles_directory() / f"{profile_id}.json").read_text())
    for file_spec in committed.files:
        path = cache_root / file_spec.path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as sink:
            sink.truncate(file_spec.size_bytes)


def _advertised(server) -> set[str]:
    async def listed() -> set[str]:
        async with Client(server, mode=PROTOCOL_VERSION) as client:
            return {tool.name for tool in (await client.list_tools()).tools}

    return anyio.run(listed)


def test_build_server_offers_track_objects_once_both_profiles_have_bytes(tmp_path: Path) -> None:
    cache_root = tmp_path / "models"
    _install(cache_root, "person-pose-v1")
    configuration = _configuration(tmp_path, MEDIA_MCP_MODEL_CACHE_ROOT=str(cache_root))

    assert "track_objects" not in _advertised(build_server(configuration))
    with pytest.raises(ConfigurationError, match="re-identification override"):
        build_server(configuration, tracking=Override())

    _install(cache_root, "person-reid-v1")

    assert "track_objects" in _advertised(build_server(configuration, tracking=Override()))
