# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""mcp-servers/up.sh end to end, with Docker and the host stubbed: the .env it writes, the workspace it prepares,
and whether it starts the containers at all.

The library tests check each function; these check that up.sh calls them, in an order that holds. A copy of the
scripts and compose files runs, so the checkout's own .env and workspace are never touched. ``docker`` is a stub that
reports the daemon's mode and records ``compose up`` instead of starting anything; ``docker compose config``, which
needs no daemon, goes to the pinned ``.tools/bin/docker-compose`` (``./check.sh --test`` installs it; CI's docker CLI
has no Compose plugin), so paths resolve exactly as Compose resolves them.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from maif_tests.shell import MCP, SS_STUB, run_bash, write_stub

#: Compose, pinned like the installer's option tests use it, so the result does not depend on the host's Docker.
COMPOSE = MCP.parent / ".tools" / "bin" / "docker-compose"

#: What up.sh reads or runs, copied so the run cannot touch the checkout.
COPIED = (
    "up.sh",
    "lib",
    ".env.example",
    "docker-compose.yaml",
    "media-processing/acquisition",
    "media-processing/requirements-deploy.txt",
    "media-processing/requirements-build.txt",
)
#: ``docker``: the mode from ``$DOCKER_MODE`` (``down`` fails like an unreachable daemon), no running containers, and
#: ``compose up`` logged to ``$UP_LOG``.
DOCKER_STUB = """case "$1" in
  info)
    [ "$DOCKER_MODE" = down ] && exit 1
    printf 'name=seccomp,profile=builtin\\n'
    [ "$DOCKER_MODE" = rootless ] && printf 'name=rootless\\n'
    exit 0 ;;
  compose)
    shift
    case "$*" in
      config*) exec "$COMPOSE" "$@" ;;
      ps*) exit 0 ;;
      "up -d --wait") echo up >> "$UP_LOG"; exit 0 ;;
    esac ;;
esac
echo "unexpected: docker $*" >> "$UP_LOG"
exit 1
"""


class UpSh:
    """A copy of mcp-servers/ and the stubs up.sh runs with."""

    def __init__(self, root: Path) -> None:
        self.mcp = root / "mcp-servers"
        for name in COPIED:
            source, target = MCP / name, self.mcp / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                shutil.copy2(source, target)
        self.demo_env = root / "ui" / "demo" / ".env"
        self.stubs = root / "stubs"
        self.log = root / "up.log"
        write_stub(self.stubs, "docker", DOCKER_STUB)
        write_stub(self.stubs, "ss", SS_STUB)
        write_stub(self.stubs, "make", "exit 0\n")
        write_stub(self.stubs, "curl", 'echo \'"name":"transcribe_audio"\'\n')
        self.env = {
            "COMPOSE": str(COMPOSE),
            "UP_LOG": str(self.log),
            "TAKEN": "",
            "DOCKER_MODE": "rootful",
            # agentuser's password for the toolkit's agentdb, which installation.sh exports before it runs up.sh.
            "POSTGRES_PASSWORD": "test-password",
        }

    def run(self, **env: str) -> tuple[int, str]:
        self.log.unlink(missing_ok=True)
        done = run_bash("./up.sh", cwd=self.mcp, stubs=self.stubs, env={**self.env, **env}, timeout=120)
        return done.returncode, done.stdout + done.stderr

    @property
    def started(self) -> bool:
        return self.log.exists() and "up" in self.log.read_text(encoding="utf-8").split()

    def env_file(self) -> dict[str, str]:
        text = (self.mcp / ".env").read_text(encoding="utf-8")
        return dict(line.split("=", 1) for line in text.splitlines() if "=" in line and not line.startswith("#"))

    def set_env(self, name: str, value: str | None) -> None:
        """Set (or, with None, delete) one line of the copy's .env, as an operator or an older up.sh would."""
        lines = [
            line
            for line in (self.mcp / ".env").read_text(encoding="utf-8").splitlines()
            if not line.startswith(f"{name}=")
        ]
        lines += [] if value is None else [f"{name}={value}"]
        (self.mcp / ".env").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture(name="up_sh")
def up_sh_fixture(tmp_path: Path) -> UpSh:
    assert COMPOSE.is_file(), f"{COMPOSE} is missing; ./check.sh --test installs it"
    return UpSh(tmp_path)


def test_a_fresh_install_on_rootful_docker(up_sh: UpSh) -> None:
    """The user's own uid, a free port for each server, and every mounted folder made before Compose starts."""
    status, output = up_sh.run(TAKEN="8765 8766")

    env = up_sh.env_file()
    assert status == 0, output
    assert up_sh.started
    assert env["MEDIA_CONTAINER_UID"] == str(os.getuid())
    ports = [env["VIDEO_SEARCH_PORT"], env["MEDIA_PROCESSING_PORT"], env["MEDIA_CURATION_PORT"]]
    assert ports == ["8000", "8767", "8768"], ports
    workspace = up_sh.mcp / "media-processing" / ".workspace"
    assert (workspace / "inputs").is_dir()
    assert (up_sh.mcp / "media-processing" / ".models").is_dir()


def test_a_switch_to_rootless_since_the_install_is_followed(up_sh: UpSh) -> None:
    up_sh.run()

    status, output = up_sh.run(DOCKER_MODE="rootless")

    assert status == 0, output
    assert (up_sh.env_file()["MEDIA_CONTAINER_UID"], up_sh.env_file()["MEDIA_CONTAINER_GID"]) == ("0", "0")
    assert "the containers were set to run as" in output


def test_the_workspace_is_prepared_where_compose_mounts_it(up_sh: UpSh, tmp_path: Path) -> None:
    """Compose expands variables in .env; a raw read of it would prepare a folder nobody mounts."""
    up_sh.run()
    up_sh.set_env("MEDIA_WORKSPACE_HOST_PATH", "${HOME}/elsewhere")

    status, output = up_sh.run(HOME=str(tmp_path))

    assert status == 0, output
    assert (tmp_path / "elsewhere" / "inputs").is_dir()
    assert not (up_sh.mcp / "${HOME}").exists()


def test_an_old_env_without_a_curation_port_gets_one_nobody_uses(up_sh: UpSh) -> None:
    """Before media-curation existed, media-processing could get 8766 when 8765 was taken."""
    up_sh.run()
    up_sh.set_env("MEDIA_PROCESSING_PORT", "8766")
    up_sh.set_env("MEDIA_CURATION_PORT", None)

    status, output = up_sh.run()

    assert status == 0, output
    assert up_sh.env_file()["MEDIA_CURATION_PORT"] not in {"8766", up_sh.env_file()["VIDEO_SEARCH_PORT"]}


def test_an_env_giving_two_servers_one_port_is_refused(up_sh: UpSh) -> None:
    up_sh.run()
    up_sh.set_env("MEDIA_CURATION_PORT", up_sh.env_file()["MEDIA_PROCESSING_PORT"])

    status, output = up_sh.run()

    assert status != 0
    assert not up_sh.started
    assert "are both set to port" in output, output


def test_an_exported_cdpath_leaves_the_container_user_numeric(up_sh: UpSh) -> None:
    status, output = up_sh.run(CDPATH=".")

    assert status == 0, output
    assert up_sh.env_file()["MEDIA_CONTAINER_UID"] == str(os.getuid())


def test_a_quoted_port_is_read_as_compose_reads_it(up_sh: UpSh) -> None:
    """Compose strips the quotes; a raw read of .env saw two different ports where Compose binds one twice."""
    up_sh.run()
    port = up_sh.env_file()["MEDIA_PROCESSING_PORT"]
    up_sh.set_env("MEDIA_CURATION_PORT", f'"{port}"')

    status, output = up_sh.run()

    assert status != 0
    assert not up_sh.started
    assert f"are both set to port {port}" in output, output


def test_compose_s_own_error_reaches_the_operator(up_sh: UpSh) -> None:
    up_sh.run()
    (up_sh.mcp / "docker-compose.override.yaml").write_text("services: [not, a, mapping\n", encoding="utf-8")

    status, output = up_sh.run()

    assert status != 0
    assert "docker compose config failed" in output
    assert "yaml" in output.lower(), output


def test_a_developer_s_own_settings_do_not_steer_the_run(
    up_sh: UpSh, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """These tests prepare folders: a MEDIA_WORKSPACE_HOST_PATH exported in the shell running them must not leak in."""
    monkeypatch.setenv("MEDIA_WORKSPACE_HOST_PATH", str(tmp_path / "a-developer-s-real-workspace"))

    status, output = up_sh.run()

    assert status == 0, output
    assert not (tmp_path / "a-developer-s-real-workspace").exists()


@pytest.mark.parametrize("value", ["${HOME}", "~", "/"], ids=["home-variable", "tilde", "root"])
def test_a_home_or_system_folder_is_refused_as_the_workspace(up_sh: UpSh, tmp_path: Path, value: str) -> None:
    """The containers mount the workspace read-write; a typo must not hand them a home folder or `/`."""
    home = tmp_path / "home"
    home.mkdir()
    up_sh.run()
    up_sh.set_env("MEDIA_WORKSPACE_HOST_PATH", value)

    status, output = up_sh.run(HOME=str(home))

    assert status != 0
    assert not up_sh.started
    assert "a system or home folder" in output, output
    assert not (home / "inputs").exists()


def test_the_demo_ui_s_env_follows_the_workspace_and_the_user(up_sh: UpSh) -> None:
    """The demo writes the workspace too (uploads), and a `docker compose up -d` in ui/demo reads its own .env."""
    up_sh.demo_env.parent.mkdir(parents=True)
    up_sh.demo_env.write_text("IMF_DEMO_PASSWORD=kept\n", encoding="utf-8")

    up_sh.run()
    first = dict(line.split("=", 1) for line in up_sh.demo_env.read_text(encoding="utf-8").splitlines())
    up_sh.run(DOCKER_MODE="rootless")
    second = dict(line.split("=", 1) for line in up_sh.demo_env.read_text(encoding="utf-8").splitlines())

    assert first["MEDIA_WORKSPACE_HOST_PATH"] == str(up_sh.mcp / "media-processing" / ".workspace")
    assert first["MEDIA_CONTAINER_UID"] == str(os.getuid())
    assert (second["MEDIA_CONTAINER_UID"], second["MEDIA_CONTAINER_GID"]) == ("0", "0")
    assert second["IMF_DEMO_PASSWORD"] == "kept"


def test_a_run_as_typed_in_the_shell_is_not_kept(up_sh: UpSh) -> None:
    up_sh.run()

    status, output = up_sh.run(RUN_AS="0:0")

    assert status == 0, output
    assert "until up.sh runs without it" in output
    assert "RUN_AS" not in up_sh.env_file()
