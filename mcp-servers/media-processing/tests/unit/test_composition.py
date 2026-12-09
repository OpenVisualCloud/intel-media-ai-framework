# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What one environment variable turns on, and what a disagreeing cache does to startup.

`MEDIA_MCP_MODEL_CACHE_ROOT` alone installs every committed profile whose bytes are present, so the
two halves worth proving here are the mapping — one resolver per installed profile, keyed by identity
and version — and the discriminating rule around a cache that disagrees with a committed document:
absent bytes are a profile that is simply not installed, while present bytes that disagree are an
operator error that must stop the process rather than read as a tool that quietly does not exist.

Sparse files stand in for model bytes throughout. Discovery is presence and size only, by design, so
the recorded size is the whole input; hashing happens per call.
"""

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from media_mcp.composition import (
    build_server,
    detection_dependencies,
    installed_profiles,
    report_installed_profiles,
)
from media_mcp.configuration import ConfigurationError, ServerConfiguration
from media_mcp.pipelines.models import ModelProfile, ModelProfileResolver, profiles_directory

#: The committed detection profile. Three files, because an Ultralytics export needs its metadata
#: sidecar beside the network — which is why the two-file cases below use the text detector.
DETECTION = "coco-detection-v1"
TEXT_DETECTION = "text-detection-v1"


def _committed(profile_id: str) -> ModelProfile:
    """The committed document, read the way the runtime reads it: from the package, never the cache."""
    document = profiles_directory() / f"{profile_id}.json"
    return ModelProfile.model_validate_json(document.read_text(encoding="utf-8"))


def _install(cache_root: Path, profile_id: str, *, size_delta: int = 0) -> list[Path]:
    """Materialise every file of a committed profile at its recorded size.

    `size_delta` is what makes the corrupt case constructible: a file present at the wrong size is
    the disagreement discovery can see without reading a multi-gigabyte network.
    """
    installed = []
    for file_spec in _committed(profile_id).files:
        path = cache_root / file_spec.path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as sink:
            sink.truncate(file_spec.size_bytes + size_delta)
        installed.append(path)
    return installed


def _configuration(tmp_path: Path, cache_root: Path | None = None) -> ServerConfiguration:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir(exist_ok=True)
    environment = {"MEDIA_MCP_WORKSPACE_ROOT": str(workspace_root)}
    if cache_root is not None:
        environment["MEDIA_MCP_MODEL_CACHE_ROOT"] = str(cache_root)
    return ServerConfiguration.from_environment(environment)


def _cache(tmp_path: Path) -> Path:
    cache_root = tmp_path / "models"
    cache_root.mkdir(exist_ok=True)
    return cache_root


def test_the_model_cache_root_alone_installs_every_profile_whose_bytes_are_present(
    tmp_path: Path,
) -> None:
    """One variable, every installed profile — and one resolver each, keyed by identity and version.

    Both committed profiles are installed here, and only the detector's reaches `detect_objects`: a
    role is how a tool selects a profile, so a text detector present in the cache must not arrive as
    a detection profile.
    """
    cache_root = _cache(tmp_path)
    _install(cache_root, DETECTION)
    _install(cache_root, TEXT_DETECTION)

    installed = installed_profiles(cache_root)

    assert [profile.profile_id for profile in installed.for_role("object_detection")] == [DETECTION]
    assert [profile.profile_id for profile in installed.for_role("text_detection")] == [TEXT_DETECTION]
    detection = detection_dependencies(installed)
    assert detection is not None
    assert set(detection.profiles) == {(DETECTION, 1)}
    resolver = detection.profiles[(DETECTION, 1)]
    assert isinstance(resolver, ModelProfileResolver)
    # Distinct resolvers rather than one shared object, because each carries its own committed
    # document: the pair below is what a second detection profile would have to be.
    assert resolver is not installed.resolvers_for_role("text_detection")[(TEXT_DETECTION, 1)]


def test_an_unconfigured_cache_root_registers_no_detection_profile(tmp_path: Path) -> None:
    """No cache configured is a valid server with fewer tools, not a broken one."""
    configuration = _configuration(tmp_path)

    assert configuration.model_cache_root is None
    assert detection_dependencies(installed_profiles(None)) is None
    # It builds, which is the whole claim: a deployment serving only media mechanics is normal.
    assert build_server(configuration) is not None


def test_an_empty_cache_root_registers_no_detection_profile(tmp_path: Path) -> None:
    """Absent bytes mean the profile is not installed. Normal, quiet, and not a failure."""
    cache_root = _cache(tmp_path)

    installed = installed_profiles(cache_root)

    assert installed.for_role("object_detection") == []
    assert detection_dependencies(installed) is None
    assert build_server(_configuration(tmp_path, cache_root)) is not None


@pytest.mark.security
def test_cached_bytes_at_the_wrong_size_fail_at_startup_naming_the_profile(
    tmp_path: Path,
) -> None:
    """Present but disagreeing with the committed document is an operator error, not a missing tool.

    It has to fail here, at construction, because there is no runtime "tool unavailable" path: a
    server that started would advertise `detect_objects` and fail every call to it.
    """
    cache_root = _cache(tmp_path)
    _install(cache_root, DETECTION, size_delta=-1)

    with pytest.raises(ConfigurationError, match=DETECTION):
        build_server(_configuration(tmp_path, cache_root))


def test_one_cached_file_of_a_pair_fails_at_startup_naming_the_profile(tmp_path: Path) -> None:
    """A half-installed profile is the state a partial or interrupted acquisition leaves behind."""
    cache_root = _cache(tmp_path)
    network, weights = _install(cache_root, TEXT_DETECTION)  # pylint: disable=unbalanced-tuple-unpacking  # a profile's network and weights
    weights.unlink()

    with pytest.raises(ConfigurationError, match=TEXT_DETECTION):
        build_server(_configuration(tmp_path, cache_root))
    assert network.exists()


@pytest.mark.security
def test_a_cached_path_that_is_not_a_regular_file_fails_at_startup(tmp_path: Path) -> None:
    """Path policy applies at discovery too: a directory where a network belongs is not absent bytes."""
    cache_root = _cache(tmp_path)
    network, _ = _install(cache_root, TEXT_DETECTION)  # pylint: disable=unbalanced-tuple-unpacking  # a profile's network and weights
    network.unlink()
    network.mkdir()

    with pytest.raises(ConfigurationError, match=TEXT_DETECTION):
        build_server(_configuration(tmp_path, cache_root))


def test_the_installed_profiles_are_announced_on_stderr(tmp_path: Path, capsys) -> None:
    """A silently toolless server is the failure this design replaces, so startup says what it has.

    stdout carries the JSON-RPC stream over stdio, so the announcement goes to stderr, the way the
    HTTP transport already announces its bind address.
    """
    cache_root = _cache(tmp_path)
    _install(cache_root, DETECTION)

    report_installed_profiles(installed_profiles(cache_root))

    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"{DETECTION}@1" in captured.err
    assert "object_detection" in captured.err
    assert TEXT_DETECTION not in captured.err


def test_an_empty_cache_root_is_announced_as_installing_nothing(tmp_path: Path, capsys) -> None:
    """The line an operator reads when a tool they expected is missing, and the reason it is."""
    report_installed_profiles(installed_profiles(_cache(tmp_path)))

    captured = capsys.readouterr()
    assert "no local model profile is installed" in captured.err


def _operator_profile(tmp_path: Path, cache_root: Path) -> tuple[str, Path]:
    """One operator detection profile, its bytes in the cache and its document in the operator root.

    The identifier is derived here from the documented rule, so a change to it fails this file.
    """
    files = []
    # The committed detector's network declares `model_type=YOLO`, so its sidecar comes too.
    for role, name, payload in (
        ("network", "model.xml", b"<net/>"),
        ("weights", "model.bin", b"w"),
        ("metadata", "metadata.yaml", b"task: detect\n"),
    ):
        path = cache_root / "operator-models" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        files.append(
            {
                "role": role,
                "path": f"operator-models/{name}",
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    content = _committed(DETECTION).model_dump(mode="json", exclude={"profile_id"})
    content.update(files=files, pin="operator_supplied")
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
    profile_id = f"operator.tiny-{hashlib.sha256(canonical.encode()).hexdigest()[:16]}"
    operator_root = tmp_path / "operator-profiles"
    operator_root.mkdir(exist_ok=True)
    (operator_root / f"{profile_id}.json").write_text(
        json.dumps({"profile_id": profile_id, **content}), encoding="utf-8"
    )
    return profile_id, operator_root


def test_an_operator_profile_is_announced_as_operator_supplied_and_unreviewed(tmp_path: Path, capsys) -> None:
    """The operator's log says which installed profiles nobody in this repository reviewed."""
    cache_root = _cache(tmp_path)
    _install(cache_root, DETECTION)
    profile_id, operator_root = _operator_profile(tmp_path, cache_root)

    installed = installed_profiles(cache_root, operator_root)
    report_installed_profiles(installed)

    err = capsys.readouterr().err
    assert f"{DETECTION}@1 (object_detection)," in err
    assert f"{profile_id}@1 (object_detection, operator-supplied, not reviewed by this repository)" in err
    detection = detection_dependencies(installed)
    assert detection is not None
    assert set(detection.profiles) == {(DETECTION, 1), (profile_id, 1)}


@pytest.mark.security
def test_a_broken_operator_profile_fails_at_startup_naming_the_operator_root_variable(
    tmp_path: Path,
) -> None:
    """The operator's document, so the message points at their variable, not at this repository."""
    cache_root = _cache(tmp_path)
    profile_id, operator_root = _operator_profile(tmp_path, cache_root)
    (cache_root / "operator-models" / "model.bin").unlink()
    configuration = _configuration(tmp_path, cache_root)
    configuration = dataclasses.replace(configuration, operator_profile_root=operator_root)

    with pytest.raises(ConfigurationError) as refused:
        build_server(configuration)

    message = str(refused.value)
    assert "MEDIA_MCP_OPERATOR_PROFILE_ROOT" in message
    assert profile_id in message
    assert "defect" not in message
