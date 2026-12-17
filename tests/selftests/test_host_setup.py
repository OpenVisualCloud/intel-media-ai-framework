# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""mcp-servers/lib/host_setup.py, the host preparation up.sh runs before Compose starts the MCP servers.

Its inputs (the commands it runs, who owns a path, the daemon's mode) are passed in, so each rule is tested on its
own, offline. tests/selftests/test_up_sh.py runs the whole of up.sh, and scenarios/ownership real Docker daemons.
"""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404  # only CompletedProcess, for the fake runner
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from maif_tests.shell import load_host_setup

host = load_host_setup()
ME = os.getuid()
LOGIN = f"{ME}:{host.acquisition_identity.login_gid()}"
OTHER = 4242


def _done(stdout: str = "", returncode: int = 0, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def _compose_config(workspace: Path, models: Path, ports: dict[str, str] | None = None) -> str:
    """What `docker compose config --format json` prints, cut down to what matters here, secrets included."""
    ports = ports or {"video-curation-search": "8000", "media-processing": "8765", "media-curation": "8766"}
    services: dict[str, Any] = {
        name: {"ports": [{"published": port, "target": 8000}], "environment": {"PGPASSWORD": "sekret"}}
        for name, port in ports.items()
    }
    services["media-processing"]["volumes"] = [
        {"type": "bind", "source": str(workspace), "target": "/workspace"},
        {"type": "bind", "source": str(models), "target": "/models", "read_only": True},
    ]
    return json.dumps({"services": services})


def _facts(tmp_path: Path, **ports: str) -> Any:
    config = _compose_config(tmp_path / "workspace", tmp_path / "models", ports or None)
    return host.ComposeFacts.load(lambda argv: _done(config))


# --- .env ---------------------------------------------------------------------------------------------------------


def test_set_env_replaces_in_place_appends_and_drops_a_later_duplicate(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("A=1\nB=2\nA=3\n# A=commented\n", encoding="utf-8")
    env.chmod(0o600)

    host.set_env(env, "A", "x&y\\1")
    host.set_env(env, "C", "new")

    assert env.read_text(encoding="utf-8") == "A=x&y\\1\nB=2\n# A=commented\nC=new\n"
    assert env.stat().st_mode & 0o777 == 0o600
    assert host.read_env(env) == {"A": "x&y\\1", "B": "2", "C": "new"}


# --- Compose ------------------------------------------------------------------------------------------------------


def test_compose_facts_keep_mounts_and_ports_and_nothing_else(tmp_path: Path) -> None:
    facts = _facts(tmp_path)

    assert facts.mount_source("media-processing", "/workspace") == tmp_path / "workspace"
    assert facts.published_port("media-curation", "MEDIA_CURATION_PORT") == 8766
    assert "sekret" not in repr(facts)


def test_a_compose_failure_carries_compose_s_own_error() -> None:
    with pytest.raises(host.Refusal, match="yaml: line 3"):
        host.ComposeFacts.load(lambda argv: _done(returncode=15, stderr="yaml: line 3: mapping values"))


# --- The containers' user -----------------------------------------------------------------------------------------


def _detector(mode: str | None) -> Any:
    """Detection for a daemon in ``mode`` ("rootless", "rootful", or None for one whose mode cannot be read)."""

    def detect(override: str | None) -> str:
        if override:
            return override
        if mode is None:
            raise RuntimeError("could not tell whether the Docker daemon is rootless")
        return "0:0" if mode == "rootless" else LOGIN

    return detect


def _reconcile(tmp_path: Path, env: str, mode: str | None, shell_run_as: str | None = None) -> tuple[Any, dict]:
    env_file = tmp_path / ".env"
    env_file.write_text(env, encoding="utf-8")
    messages = host.reconcile_identity(env_file, shell_run_as, _detector(mode))
    return messages, host.read_env(env_file)


def _user(values: dict) -> str:
    return f"{values.get('MEDIA_CONTAINER_UID')}:{values.get('MEDIA_CONTAINER_GID')}"


@pytest.mark.parametrize(
    ("recorded", "mode", "expected"),
    [(LOGIN, "rootless", "0:0"), ("0:0", "rootful", LOGIN)],
    ids=["rootful-then-rootless", "rootless-then-rootful"],
)
def test_a_mode_switch_is_followed_with_a_warning(tmp_path: Path, recorded: str, mode: str, expected: str) -> None:
    uid, gid = recorded.split(":")
    messages, values = _reconcile(tmp_path, f"MEDIA_CONTAINER_UID={uid}\nMEDIA_CONTAINER_GID={gid}\n", mode)

    assert _user(values) == expected
    assert [level for level, _ in messages] == ["warn"], messages


def test_a_value_that_still_fits_is_left_alone_quietly(tmp_path: Path) -> None:
    messages, values = _reconcile(tmp_path, "MEDIA_CONTAINER_UID=0\nMEDIA_CONTAINER_GID=0\n", "rootless")

    assert (messages, _user(values)) == ([], "0:0")


def test_a_group_from_another_shell_is_set_to_the_login_group(tmp_path: Path) -> None:
    """The installer's `sg docker` recorded the docker group; the login group is the one every run gets now."""
    messages, values = _reconcile(tmp_path, f"MEDIA_CONTAINER_UID={ME}\nMEDIA_CONTAINER_GID=988\n", "rootful")

    assert _user(values) == LOGIN
    assert messages == [("say", f"the containers' group changes from 988 to {LOGIN.split(':')[1]}, your login group")]


def test_a_run_as_kept_in_env_is_used_and_announced_and_a_disagreeing_daemon_is_named(tmp_path: Path) -> None:
    """For a daemon whose mode cannot be detected (Docker-in-Docker reads as rootful), RUN_AS in .env stays."""
    messages, values = _reconcile(
        tmp_path, "RUN_AS=0:0\nMEDIA_CONTAINER_UID=0\nMEDIA_CONTAINER_GID=0\n", "rootful"
    )  # fmt: skip

    assert _user(values) == "0:0"
    assert messages[0][1].startswith("the containers run as 0:0, from RUN_AS in")
    assert messages[1] == ("warn", f"  this Docker daemon looks rootful, where {LOGIN} would write as you")


def test_a_run_as_in_the_shell_applies_to_that_run_only(tmp_path: Path) -> None:
    messages, values = _reconcile(tmp_path, f"MEDIA_CONTAINER_UID={ME}\n", "rootful", shell_run_as="0:0")

    assert _user(values) == "0:0"
    assert "RUN_AS" not in values, "a RUN_AS typed for one run was written into .env"
    assert "until up.sh runs without it" in messages[0][1]


def test_an_unreadable_mode_keeps_the_recorded_value(tmp_path: Path) -> None:
    """A daemon that is down is reported by whatever needs it next, not by refusing a working .env."""
    messages, values = _reconcile(tmp_path, "MEDIA_CONTAINER_UID=0\nMEDIA_CONTAINER_GID=0\n", None)

    assert _user(values) == "0:0"
    assert messages[0][0] == "warn" and "cannot tell whether this Docker daemon is rootless" in messages[0][1]


@pytest.mark.parametrize("env", ["POSTGRES_PASSWORD=x\n", "MEDIA_CONTAINER_UID=abc\nMEDIA_CONTAINER_GID=0\n"])
def test_an_unreadable_mode_with_no_usable_record_stops(tmp_path: Path, env: str) -> None:
    with pytest.raises(host.Refusal):
        _reconcile(tmp_path, env, None)


def test_a_malformed_value_from_detection_stops(tmp_path: Path) -> None:
    with pytest.raises(host.Refusal, match="not uid:gid"):
        _reconcile(tmp_path, "MEDIA_CONTAINER_UID=0\n", "rootful", shell_run_as="/tmp/media-processing:0")


# --- The workspace ------------------------------------------------------------------------------------------------


def _owners(foreign: set[Path]) -> Any:
    """An owner lookup that says OTHER for the given paths and this user for the rest."""
    return lambda path: OTHER if path in foreign else ME


def _prepare(tmp_path: Path, foreign: set[Path] = frozenset(), home: Path | None = None) -> Path:  # type: ignore[assignment]
    return host.prepare_workspace(_facts(tmp_path), uid=ME, home=home, owner=_owners(set(foreign)))


def test_the_mounted_folders_are_created(tmp_path: Path) -> None:
    workspace = _prepare(tmp_path)

    assert (workspace / "inputs").is_dir()
    assert (tmp_path / "models").is_dir()


@pytest.mark.parametrize("where", ["/", "/etc", "home", "a-parent-of-home"])
def test_a_system_or_home_folder_is_refused_before_anything_is_made(tmp_path: Path, where: str) -> None:
    """The containers mount the workspace read-write; a typo in .env must not hand them a home folder or `/`."""
    home = tmp_path / "parent" / "home"
    home.mkdir(parents=True)
    workspace = {"/": Path("/"), "/etc": Path("/etc"), "home": home, "a-parent-of-home": home.parent}[where]
    facts = host.ComposeFacts.load(lambda argv: _done(_compose_config(workspace, tmp_path / "models")))

    with pytest.raises(host.Refusal, match="a system or home folder"):
        host.prepare_workspace(facts, uid=ME, home=home)
    assert not (home / "inputs").exists()


def test_an_input_another_user_owns_is_fine_because_it_is_only_read(tmp_path: Path) -> None:
    (tmp_path / "workspace" / "inputs").mkdir(parents=True)
    video = tmp_path / "workspace" / "inputs" / "copied-by-root.mp4"
    video.write_bytes(b"\0")

    _prepare(tmp_path, foreign={video})


def test_only_the_foreign_folders_are_named_and_chowned(tmp_path: Path) -> None:
    """Docker made artifacts/ and artifacts/frames/ for the demo's mount, the reported case: the advice changes those,
    not the operator's videos in inputs/."""
    workspace = tmp_path / "workspace"
    (workspace / "artifacts" / "frames").mkdir(parents=True)
    (workspace / "inputs").mkdir()

    with pytest.raises(host.Refusal) as refusal:
        _prepare(tmp_path, foreign={workspace / "artifacts", workspace / "artifacts" / "frames"})

    message = str(refusal.value)
    assert f"sudo chown -R {LOGIN} {workspace / 'artifacts'}" in message
    assert "frames" not in message.split("Give them back", 1)[1], "a folder below a foreign one was chowned twice"
    assert f"sudo chown -R {LOGIN} {workspace}\n" not in message


def test_a_foreign_folder_deep_in_the_store_is_found(tmp_path: Path) -> None:
    deep = tmp_path / "workspace" / "artifacts" / ".provenance" / "frames"
    deep.mkdir(parents=True)

    with pytest.raises(host.Refusal) as refusal:
        _prepare(tmp_path, foreign={deep})

    assert f"sudo chown -R {LOGIN} {deep}" in str(refusal.value)


def test_a_foreign_workspace_folder_itself_is_chowned_without_recursion(tmp_path: Path) -> None:
    """Its contents may be the operator's; only the folder the containers create their own folders in changes."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    with pytest.raises(host.Refusal) as refusal:
        _prepare(tmp_path, foreign={workspace})

    assert f"sudo chown {LOGIN} {workspace}" in str(refusal.value)
    assert "chown -R" not in str(refusal.value)


def test_a_symlinked_workspace_is_checked_where_it_points(tmp_path: Path) -> None:
    """The bind mount follows the link, so the check does too."""
    real = tmp_path / "real"
    (real / "artifacts").mkdir(parents=True)
    (tmp_path / "workspace").symlink_to(real)

    with pytest.raises(host.Refusal) as refusal:
        _prepare(tmp_path, foreign={real / "artifacts"})

    assert str(real / "artifacts") in str(refusal.value)


@pytest.mark.skipif(os.getuid() == 0, reason="root reads every folder")
def test_a_foreign_workspace_this_user_cannot_read_gets_the_fix_not_a_traceback(tmp_path: Path) -> None:
    """A workspace another user made at mode 0700 cannot be looked into; it is named alone, and once it is this
    user's, the next run looks inside."""
    workspace = tmp_path / "workspace"
    (workspace / "inputs").mkdir(parents=True)
    workspace.chmod(0)
    try:
        with pytest.raises(host.Refusal) as refusal:
            _prepare(tmp_path, foreign={workspace})
    finally:
        workspace.chmod(0o755)

    assert f"sudo chown {LOGIN} {workspace}" in str(refusal.value)


def test_folders_deeper_than_media_processing_s_own_check_are_not_scanned(tmp_path: Path) -> None:
    """Below the store's own folders media-processing makes everything itself; reading them all on every run would
    walk every frame."""
    deeper = tmp_path / "workspace" / "artifacts" / "frames" / "made-by-media-processing"
    deeper.mkdir(parents=True)

    _prepare(tmp_path, foreign={deeper})


def test_the_demo_env_follows_the_workspace_and_user(tmp_path: Path) -> None:
    demo_env = tmp_path / "demo.env"
    demo_env.write_text("IMF_DEMO_PASSWORD=x\nMEDIA_CONTAINER_UID=1000\n", encoding="utf-8")
    mcp_env = tmp_path / "mcp.env"
    mcp_env.write_text("MEDIA_CONTAINER_UID=0\nMEDIA_CONTAINER_GID=0\n", encoding="utf-8")

    assert host.sync_demo_env(demo_env, tmp_path / "workspace", mcp_env)

    assert host.read_env(demo_env) == {
        "IMF_DEMO_PASSWORD": "x",
        "MEDIA_CONTAINER_UID": "0",
        "MEDIA_WORKSPACE_HOST_PATH": str(tmp_path / "workspace"),
        "MEDIA_CONTAINER_GID": "0",
    }
    assert not host.sync_demo_env(tmp_path / "no-demo.env", tmp_path / "workspace", mcp_env)
    assert not host.sync_demo_env(demo_env, tmp_path / "workspace", mcp_env), "an unchanged file was reported changed"


def test_a_dollar_in_the_workspace_path_is_kept_from_compose_s_expansion(tmp_path: Path) -> None:
    demo_env = tmp_path / "demo.env"
    demo_env.write_text("", encoding="utf-8")
    mcp_env = tmp_path / "mcp.env"
    mcp_env.write_text("MEDIA_CONTAINER_UID=0\nMEDIA_CONTAINER_GID=0\n", encoding="utf-8")

    host.sync_demo_env(demo_env, Path("/srv/ws$HOME"), mcp_env)

    assert host.read_env(demo_env)["MEDIA_WORKSPACE_HOST_PATH"] == "/srv/ws$$HOME"


# --- Ports --------------------------------------------------------------------------------------------------------


def _host_with(taken: set[int], ours: set[int] = frozenset()) -> Any:  # type: ignore[assignment]
    """A runner answering `ss` for ``taken`` ports and `docker compose ps` for this project's ``ours``."""

    def runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if argv[0] == "ss":
            port = int(argv[-1].rsplit(":", 1)[1])
            return _done(f'LISTEN 0 4096 127.0.0.1:{port} users:(("x",pid=1))\n' if port in taken else "")
        return _done("".join(json.dumps({"Publishers": [{"PublishedPort": port}]}) + "\n" for port in ours))

    return runner


PAIRS = [("VIDEO_SEARCH_PORT", 8000), ("MEDIA_PROCESSING_PORT", 8765), ("MEDIA_CURATION_PORT", 8766)]


@pytest.mark.parametrize(
    ("taken", "expected"),
    [
        (set(), [8000, 8765, 8766]),
        ({8765, 8766}, [8000, 8767, 8768]),
        ({8765}, [8000, 8766, 8767]),
        ({8000, 8001, 8765, 8766, 8767}, [8002, 8768, 8769]),
    ],
    ids=["all-free", "both-media-defaults-taken", "default-taken-by-an-earlier-pick", "runs-of-taken-ports"],
)
def test_every_server_gets_its_own_free_port(taken: set[int], expected: list[int]) -> None:
    """None is bound until Compose starts, so each pick reserves its port; otherwise two would each find 8767."""
    assert [port for _, port in host.choose_ports(PAIRS, _host_with(taken))] == expected


def test_a_port_this_project_already_publishes_is_kept() -> None:
    assert [port for _, port in host.choose_ports(PAIRS, _host_with({8765}, ours={8765}))] == [8000, 8765, 8766]


def test_two_servers_on_one_port_are_refused(tmp_path: Path) -> None:
    """As Compose resolves them, so a quoted "8765" in .env counts as 8765."""
    env = tmp_path / ".env"
    env.write_text('MEDIA_CURATION_PORT="8765"\n', encoding="utf-8")

    with pytest.raises(host.Refusal, match="both set to port 8765"):
        host.check_ports(env, lambda: _facts(tmp_path, **{"video-curation-search": "8000", "media-processing": "8765",
                                                          "media-curation": "8765"}), _host_with(set()))  # fmt: skip


def test_an_old_env_without_a_curation_port_gets_one_nobody_uses(tmp_path: Path) -> None:
    """Before media-curation existed, media-processing could get 8766 when 8765 was taken."""
    env = tmp_path / ".env"
    env.write_text("MEDIA_PROCESSING_PORT=8766\n", encoding="utf-8")
    published = {"video-curation-search": "8000", "media-processing": "8766", "media-curation": "8766"}

    def load() -> Any:
        chosen = host.read_env(env).get("MEDIA_CURATION_PORT")
        return _facts(tmp_path, **{**published, **({"media-curation": chosen} if chosen else {})})

    ports = host.check_ports(env, load, _host_with(set()))

    assert ports["MEDIA_CURATION_PORT"] not in {8000, 8766}
    assert host.read_env(env)["MEDIA_CURATION_PORT"] == str(ports["MEDIA_CURATION_PORT"])


def test_a_missing_command_is_a_failed_run_and_a_missing_ss_a_free_port() -> None:
    """As the shell treated them: `ss` absent printed nothing, so every port read as free."""
    missing = host.run(["no-such-command-on-this-host", "x"])

    assert missing.returncode == 127
    assert host.port_holder(8765, lambda argv: host.run(["no-such-command-on-this-host", *argv[1:]])) == ""
