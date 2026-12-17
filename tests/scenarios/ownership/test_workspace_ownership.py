# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Every entry in the media workspace belongs to the user who installed, whatever mode the Docker daemon runs in.

The containers write the workspace as that user (``acquisition.identity`` picks the ``--user`` value for the
daemon's mode), so what goes wrong is a folder something else made. The Docker daemon creates a missing bind-mount
source itself, owned by its own user, which is root on a rootful daemon. The demo UI mounts ``artifacts/frames``;
were it created that way, media-processing, writing as the user, could not save a frame.

The scenarios run the real pieces in the installer's order against the daemon ``DOCKER_HOST`` names: up.sh's
workspace step, media-processing from mcp-servers/docker-compose.yaml, the demo UI's mounts from
ui/demo/compose.yaml, then a ``sample_frames`` call. Run them once per daemon mode, from tests/:

    uv run pytest scenarios/ownership -p no:cacheprovider
    DOCKER_HOST=unix:///var/run/docker.sock uv run pytest scenarios/ownership -p no:cacheprovider

They need the media-processing image in that daemon (``mcp-servers/up.sh`` builds it; ``MAIF_OWNERSHIP_IMAGE`` names
another build, such as one of the code under test). They skip with the reason when there is none, or when the daemon
cannot see this host's folders (a remote daemon, or a CI runner whose daemon lives in another container), since bind
mounts would then test nothing.
"""

from __future__ import annotations

import os
import pwd
import secrets
import shutil
import socket
import subprocess  # nosec B404  # the docker command lines are fixed argument lists
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

from maif_tests.clients import McpClient, ToolCall
from maif_tests.config import REPO_ROOT
from maif_tests.shell import HOST_SETUP, MCP, run_bash

MEDIA_COMPOSE = MCP / "docker-compose.yaml"
DEMO_COMPOSE = REPO_ROOT / "ui" / "demo" / "compose.yaml"


def _media_service() -> dict[str, Any]:
    loaded = yaml.safe_load(MEDIA_COMPOSE.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict), f"{MEDIA_COMPOSE} is not a YAML mapping"
    return loaded["services"]["media-processing"]


_MEDIA_SERVICE = _media_service()
#: The image and container port mcp-servers/docker-compose.yaml give media-processing.
IMAGE: str = os.environ.get("MAIF_OWNERSHIP_IMAGE") or str(_MEDIA_SERVICE["image"])
CONTAINER_PORT = str(_MEDIA_SERVICE["environment"]["MEDIA_MCP_HTTP_PORT"])
FIXTURE = MCP / "media-processing" / "tests" / "media" / "h264-aac-2s.mp4"
#: A uid nobody on the host is: under rootful Docker it is itself, under rootless a subuid. Either way not ours.
FOREIGN_UID = 4242
# The overlays are written out per run rather than kept as YAML files beside this one: the Compose hardening policy
# reads every Compose YAML in the checkout as a whole service, and an overlay inherits that hardening from the file it
# overlays. Compose fills in OWNERSHIP_IMAGE and OWNERSHIP_PROJECT from the environment the stack runs with.
#: media-processing exactly as mcp-servers/docker-compose.yaml composes it, but from the image under test.
MEDIA_IMAGE_OVERLAY = """\
services:
  media-processing:
    image: ${OWNERSHIP_IMAGE:?}
"""
#: The demo UI with its own volumes and user, but the media image and a process that only waits, so the scenarios
#: need neither the demo's image nor the stack's external networks and port.
DEMO_MOUNTS_OVERLAY = """\
services:
  demo-ui:
    image: ${OWNERSHIP_IMAGE:?}
    build: !reset {}
    container_name: ${OWNERSHIP_PROJECT:?}-demo-ui
    env_file: !reset []
    entrypoint: ["sleep", "infinity"]
    command: !reset []
    ports: !reset []
    networks: !reset []
networks: !reset {}
"""


def docker(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # nosec B603 B607  # a fixed argument list, no shell
        ["docker", *args], env=env, capture_output=True, text=True, check=False, timeout=600
    )


def as_root_in_container(folder: Path, script: str) -> subprocess.CompletedProcess[str]:
    """Run ``script`` as the container's root with ``folder`` at /w: root on the host under rootful Docker, this
    user under rootless, where it still owns every subuid. Used to plant and remove foreign-owned files."""
    return docker(
        "run", "--rm", "--network", "none", "--user", "0:0", "--entrypoint", "sh",
        "-v", f"{folder}:/w", IMAGE, "-c", script,
    )  # fmt: skip


def plant_foreign_store(workspace: Path) -> None:
    """An ``artifacts/`` another user owns, as Docker made it for the demo's mount, or an earlier run left it."""
    planted = as_root_in_container(
        workspace, f"mkdir -p /w/artifacts/frames && chown -R {FOREIGN_UID}:{FOREIGN_UID} /w/artifacts"
    )
    assert planted.returncode == 0, planted.stderr


def foreign_entries(root: Path) -> list[str]:
    """Every entry under ``root``, itself included, that this user does not own."""
    uid = os.getuid()
    found = [f". (uid {root.lstat().st_uid})"] if root.lstat().st_uid != uid else []
    for directory, folders, files in os.walk(root, onerror=lambda error: found.append(f"unreadable: {error}")):
        for name in (*folders, *files):
            owner = (Path(directory) / name).lstat().st_uid
            if owner != uid:
                found.append(f"{(Path(directory) / name).relative_to(root)} (uid {owner})")
    return found


def host_setup(*arguments: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    """lib/host_setup.py from mcp-servers/, as up.sh runs it; its messages go to stderr."""
    return run_bash(" ".join(["python3", "-I", str(HOST_SETUP), *arguments]), env=env)


def prepare_workspace(workspace: Path, models: Path) -> subprocess.CompletedProcess[str]:
    """up.sh's workspace step, with Compose resolving the workspace and model cache it is pointed at."""
    paths = {"MEDIA_WORKSPACE_HOST_PATH": str(workspace), "MEDIA_MODEL_CACHE_HOST_PATH": str(models)}
    return host_setup("prepare-workspace", env={**paths, "POSTGRES_PASSWORD": "unused-by-these-scenarios"})


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.fixture(scope="module", name="daemon")
def daemon_fixture(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Skip unless the daemon can run these scenarios at all."""
    if shutil.which("docker") is None:
        pytest.skip("docker is not installed")
    info = docker("info", "--format", "{{json .SecurityOptions}}")
    if info.returncode:
        pytest.skip(f"no Docker daemon answers: {info.stderr.strip()[:200]}")
    if docker("image", "inspect", IMAGE).returncode:
        pytest.skip(f"{IMAGE} is not in this daemon; mcp-servers/up.sh builds it")
    probe = tmp_path_factory.mktemp("probe")
    token = secrets.token_hex(8)
    (probe / "token").write_text(token, encoding="utf-8")
    # As the container's root, so a private (0700) pytest folder is readable in both modes: this is about whether
    # the daemon sees the folder at all, not about who may write it.
    if as_root_in_container(probe, "cat /w/token").stdout.strip() != token:
        pytest.skip("the daemon cannot see this host's folders, so its bind mounts would test nothing")


@dataclass
class Stack:
    """media-processing and the demo UI's mounts over one workspace, as one Compose project."""

    project: str
    workspace: Path
    models: Path
    env_file: Path
    env: dict[str, str]
    port: int
    overlays: Path

    def compose(self, *args: str, demo: bool = False) -> subprocess.CompletedProcess[str]:
        files = (DEMO_COMPOSE, self.overlays / "demo.yaml") if demo else (MEDIA_COMPOSE, self.overlays / "media.yaml")
        flags = [part for path in files for part in ("-f", str(path))]
        return docker("compose", "-p", self.project, "--env-file", str(self.env_file), *flags, *args, env=self.env)

    def start_media_processing(self) -> subprocess.CompletedProcess[str]:
        return self.compose(
            "up", "-d", "--no-deps", "--no-build", "--wait", "--wait-timeout", "120", "media-processing"
        )  # fmt: skip

    def install(self, *, demo: bool = True) -> None:
        """The installer's order: up.sh's workspace step, media-processing, then the demo UI."""
        prepared = prepare_workspace(self.workspace, self.models)
        assert prepared.returncode == 0, prepared.stderr
        started = self.start_media_processing()
        assert started.returncode == 0, started.stderr + self.media_logs()
        if demo:
            started = self.compose("up", "-d", "--no-build", "demo-ui", demo=True)
            assert started.returncode == 0, started.stderr
        shutil.copy(FIXTURE, self.workspace / "inputs" / FIXTURE.name)

    def sample_frames(self) -> ToolCall:
        """Two frames of the fixture, as a curation job asks for them."""
        mcp = McpClient(f"http://127.0.0.1:{self.port}/mcp", timeout_s=180)
        listing = mcp.call("list_workspace_inputs")
        assert not listing.is_error, listing.text
        source = next(s for s in listing.structured["data"]["sources"] if s["uri"].endswith("/" + FIXTURE.name))
        return mcp.call(
            "sample_frames",
            {
                "idempotency_key": f"ownership-{secrets.token_hex(4)}",
                "source": {"uri": source["uri"], "expected_sha256": source["expected_sha256"]},
                "options": {
                    "source_range": {"time_domain": "source", "start_ns": 0, "end_ns": 1_000_000_000},
                    "mode": "interval",
                    "interval_ns": 500_000_000,
                    "max_frames": 2,
                    "stream_index": 0,
                },
            },
        )

    def media_logs(self) -> str:
        logs = self.compose("logs", "--no-color", "media-processing")
        return logs.stdout + logs.stderr


@pytest.fixture(name="stack")
def stack_fixture(daemon: None, tmp_path: Path) -> Iterator[Stack]:
    del daemon  # requested for its skips
    project = f"imf-own-{secrets.token_hex(4)}"
    workspace = tmp_path / "workspace"
    models = tmp_path / "models"
    models.mkdir()
    env_file = tmp_path / "compose.env"
    # Not mcp-servers/.env: a developer's own settings would leak into the scenario.
    env_file.write_text("POSTGRES_PASSWORD=unused-by-these-scenarios\n", encoding="utf-8")
    identity = host_setup("container-identity")
    assert identity.returncode == 0, identity.stderr
    uid, gid = identity.stdout.strip().split(":")
    port = free_port()
    overlays = tmp_path / "overlays"
    overlays.mkdir()
    (overlays / "media.yaml").write_text(MEDIA_IMAGE_OVERLAY, encoding="utf-8")
    (overlays / "demo.yaml").write_text(DEMO_MOUNTS_OVERLAY, encoding="utf-8")
    env = {
        **os.environ,
        "OWNERSHIP_IMAGE": IMAGE,
        "OWNERSHIP_PROJECT": project,
        "MEDIA_WORKSPACE_HOST_PATH": str(workspace),
        "MEDIA_MODEL_CACHE_HOST_PATH": str(models),
        "MEDIA_CONTAINER_UID": uid,
        "MEDIA_CONTAINER_GID": gid,
        "MEDIA_PROCESSING_PORT": str(port),
        # The published port, plus the container's own address, which its health check dials.
        "MEDIA_MCP_HTTP_ALLOWED_HOSTS": f"127.0.0.1:{port},127.0.0.1:{CONTAINER_PORT}",
    }
    stack = Stack(project, workspace, models, env_file, env, port, overlays)
    try:
        yield stack
    finally:
        stack.compose("down", "-v", "--remove-orphans", demo=True)
        stack.compose("down", "-v", "--remove-orphans")
        if workspace.exists() and foreign_entries(workspace):
            as_root_in_container(tmp_path, "rm -rf /w/workspace")
        shutil.rmtree(tmp_path, ignore_errors=True)


def test_a_fresh_install_writes_every_workspace_file_as_the_user(stack: Stack) -> None:
    stack.install()

    sampled = stack.sample_frames()

    assert not sampled.is_error, f"{sampled.error_code}: {sampled.text}"
    foreign = foreign_entries(stack.workspace)
    assert not foreign, f"entries this user does not own: {foreign}"


def test_media_processing_refuses_to_start_on_a_store_it_cannot_write(stack: Stack) -> None:
    """A store another user owns stops the server at startup, naming the folder, instead of failing every write."""
    assert prepare_workspace(stack.workspace, stack.models).returncode == 0
    plant_foreign_store(stack.workspace)

    started = stack.start_media_processing()

    logs = stack.media_logs()
    assert started.returncode != 0, "media-processing started on a store it cannot write"
    assert "artifacts" in logs and "not writable" in logs, logs


@pytest.mark.parametrize("through_a_symlink", [False, True], ids=["by-its-path", "through-a-symlink"])
def test_the_workspace_step_refuses_a_workspace_another_user_owns(stack: Stack, through_a_symlink: bool) -> None:
    """up.sh stops with the command that fixes it, rather than starting containers that cannot write. A symlink to
    the workspace is followed, as the bind mount follows it."""
    stack.workspace.mkdir()
    plant_foreign_store(stack.workspace)
    given = stack.workspace
    if through_a_symlink:
        given = stack.workspace.parent / "workspace-link"
        given.symlink_to(stack.workspace)

    prepared = prepare_workspace(given, stack.models)

    assert prepared.returncode != 0, "the workspace step accepted a workspace another user owns"
    login_gid = pwd.getpwuid(os.getuid()).pw_gid
    assert f"sudo chown -R {os.getuid()}:{login_gid} {stack.workspace / 'artifacts'}" in prepared.stderr, (
        prepared.stderr
    )


def test_a_folder_taken_over_while_running_is_refused_for_good_and_logged(stack: Stack) -> None:
    """What the startup check cannot see: the refusal says what it is, is not retryable, and the log names it."""
    stack.install(demo=False)
    # media-processing makes its store on the first write; another user takes the spot before that.
    plant_foreign_store(stack.workspace)

    sampled = stack.sample_frames()

    assert sampled.error_code == "ARTIFACT_WRITE_FAILED", sampled.text
    assert not sampled.retryable
    assert "not writable by this server" in sampled.text
    assert "artifact store: staging an artifact failed with EACCES" in stack.media_logs()


def test_an_input_video_another_user_owns_is_used_as_it_is(stack: Stack) -> None:
    """media-processing only reads inputs, so a video copied in by root (sudo cp) needs no change of owner."""
    stack.install(demo=False)
    copied = as_root_in_container(stack.workspace, f"chown {FOREIGN_UID}:{FOREIGN_UID} /w/inputs/{FIXTURE.name}")
    assert copied.returncode == 0, copied.stderr

    prepared = prepare_workspace(stack.workspace, stack.models)
    sampled = stack.sample_frames()

    assert prepared.returncode == 0, prepared.stderr
    assert not sampled.is_error, f"{sampled.error_code}: {sampled.text}"
