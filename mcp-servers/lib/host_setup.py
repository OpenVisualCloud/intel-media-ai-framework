# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Host preparation for the MCP servers' containers, run by up.sh (and installation.sh) before Compose starts them.

The containers write the media workspace as the user who runs up.sh, under rootful and rootless Docker alike:
``acquisition.identity`` picks the ``--user`` value for that, which inverts with the daemon's mode. What goes wrong is
a folder something else made: Docker creates a missing bind-mount source itself, owned by the daemon's user (root on
a rootful daemon), and the containers then cannot write into it. So every mounted folder is created here first, as
the user; the compose files refuse to let Docker create one (``create_host_path: false``); and a folder the
containers write into that another user owns stops up.sh with the command that fixes it.

Every value checked here is read the way Compose reads it (``docker compose config``), because Compose strips quotes
and expands variables and ``~`` in .env, and a check on the raw text would check one folder or port while Compose
used another. The resolved configuration also holds every service's passwords and keys; only mounts and ports are
taken from it, in this process, and nothing of it is written anywhere.

Standard library only, for the host's own ``python3`` (3.10 or newer). Run from mcp-servers/:

    python3 -I lib/host_setup.py container-identity
    python3 -I lib/host_setup.py reconcile-identity .env
    python3 -I lib/host_setup.py choose-ports NAME:DEFAULT...
    python3 -I lib/host_setup.py prepare-workspace [--demo-env FILE]
    python3 -I lib/host_setup.py check-ports .env

A refusal exits 2 with its reason on stderr.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess  # nosec B404  # docker and ss, with fixed argument lists
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

MCP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MCP / "media-processing"))
from acquisition import identity as acquisition_identity  # noqa: E402  # pylint: disable=wrong-import-position

#: What runs a command: argv in, the completed process out (output captured as text). Tests pass their own.
Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]

#: The folders under the workspace that a container mounts on its own: the demo UI's uploads (ui/demo/compose.yaml).
#: media-processing mounts the workspace itself.
MOUNTED_FOLDERS = ("inputs",)
#: Never a media workspace: the containers mount the workspace read-write, and `chown -R` of one does real damage.
SYSTEM_FOLDERS = frozenset(
    "/ /bin /boot /dev /etc /home /lib /lib32 /lib64 /media /mnt /opt /proc /root /run /sbin /srv /sys /tmp /usr "
    "/var /var/lib /var/lib/docker".split()
)
#: The three servers' published ports, by the .env setting that chooses each.
PORT_SETTINGS = {
    "VIDEO_SEARCH_PORT": "video-curation-search",
    "MEDIA_PROCESSING_PORT": "media-processing",
    "MEDIA_CURATION_PORT": "media-curation",
}


class Refusal(Exception):
    """A reason up.sh must stop, worded for the operator."""


def run(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run a command; a missing program or a timeout comes back as a failed run, as the shell would report it."""
    try:
        return subprocess.run(  # nosec B603  # fixed argument lists, no shell
            list(argv), capture_output=True, text=True, check=False, timeout=120
        )
    except FileNotFoundError:
        return subprocess.CompletedProcess(list(argv), 127, "", f"{argv[0]}: command not found")
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(list(argv), 124, "", f"{' '.join(argv)}: timed out")


# --- .env -------------------------------------------------------------------------------------------------------


def read_env(path: Path) -> dict[str, str]:
    """Each name's last value in an env file, exactly as written (for what Compose makes of it, see ComposeFacts)."""
    values: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, separator, value = line.partition("=")
            if separator and not name.lstrip().startswith("#"):
                values[name] = value
    return values


def set_env(path: Path, name: str, value: str) -> None:
    """One ``name=value`` in an env file, in the place the name already occupies, as up.sh's set_env_value writes it.

    Appends when the name is absent and drops a later duplicate. Written to a temporary file in the same folder and
    renamed over the original, at the original's mode, because the file holds passwords and keys.
    """
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    replaced, kept = False, []
    for line in lines:
        if line.startswith(f"{name}="):
            if not replaced:
                kept.append(f"{name}={value}")
                replaced = True
            continue
        kept.append(line)
    if not replaced:
        kept.append(f"{name}={value}")
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o600
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.edit.")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as edited:
            edited.write("\n".join(kept) + "\n")
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


# --- What Compose mounts and publishes -----------------------------------------------------------------------------


@dataclass
class ComposeFacts:
    """The bind mounts and published ports of the resolved Compose configuration, and nothing else of it."""

    mounts: dict[tuple[str, str], str] = field(default_factory=dict)
    ports: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def load(cls, runner: Runner = run) -> ComposeFacts:
        done = runner(["docker", "compose", "config", "--format", "json"])
        if done.returncode != 0:
            raise Refusal(f"docker compose config failed; check .env and the compose files:\n{done.stderr.strip()}")
        facts = cls()
        for name, service in json.loads(done.stdout)["services"].items():
            for volume in service.get("volumes") or []:
                if isinstance(volume, dict) and volume.get("type") == "bind":
                    facts.mounts[(name, volume["target"])] = volume["source"]
            facts.ports[name] = [str(port.get("published", "")) for port in service.get("ports") or []]
        return facts

    def mount_source(self, service: str, target: str) -> Path:
        try:
            return Path(self.mounts[(service, target)])
        except KeyError:
            raise Refusal(f"the compose files mount nothing at {target} for {service}.") from None

    def published_port(self, service: str, setting: str) -> int:
        published = (self.ports.get(service) or [""])[0]
        if not published.isdigit():
            raise Refusal(f"the compose files publish no port for {service}; check {setting} in .env.")
        return int(published)


# --- The containers' user -----------------------------------------------------------------------------------------

#: Says what the containers would run as, given a RUN_AS override or None; raises RuntimeError when it cannot tell.
Detector = Callable[[str | None], str]
#: What reconcile_identity reports, in order: ("say" or "warn", text).
Messages = list[tuple[str, str]]


def detect_identity(override: str | None) -> str:
    """acquisition.identity's decision, for the daemon as it is now (``docker info``)."""
    rootless = None if override else acquisition_identity.daemon_is_rootless()
    return acquisition_identity.container_identity_argument(
        rootless=rootless, override=override, uid=os.getuid(), gid=acquisition_identity.login_gid()
    )


def _valid_user(value: str) -> bool:
    uid, separator, gid = value.partition(":")
    return bool(separator) and uid.isdigit() and gid.isdigit()


def reconcile_identity(env_file: Path, shell_run_as: str | None, detect: Detector = detect_identity) -> Messages:
    """Keep MEDIA_CONTAINER_UID/GID in ``env_file`` right for the daemon as it is now.

    Checked on every run, not only when .env is written: a value right for one daemon mode writes as somebody else
    under the other (a subuid, or a root without the capabilities to write the user's folders), and hosts switch.
    An operator whose daemon's mode cannot be detected (Docker-in-Docker, a remote daemon) sets RUN_AS in
    ``env_file`` to keep a value; RUN_AS in the shell applies to that run only. When the mode cannot be read at all,
    a recorded value is kept with a warning.
    """
    values = read_env(env_file)
    recorded = f"{values.get('MEDIA_CONTAINER_UID', '')}:{values.get('MEDIA_CONTAINER_GID', '')}"
    kept_run_as = values.get("RUN_AS") or None
    override = shell_run_as or kept_run_as
    messages: Messages = []
    try:
        identity = detect(override)
    except RuntimeError as error:
        if not _valid_user(recorded):
            raise Refusal(f"{error}; {env_file} records no user for the containers either.") from None
        return [("warn", f"cannot tell whether this Docker daemon is rootless ({error}), so the containers keep "
                         f"running as {recorded}, from {env_file}")]  # fmt: skip
    if not _valid_user(identity):
        raise Refusal(f"the containers' --user value came out as {identity!r}, not uid:gid; set RUN_AS=uid:gid.")
    if override:
        where = f"RUN_AS in {env_file}" if not shell_run_as else (
            f"RUN_AS in this shell, until up.sh runs without it (put RUN_AS={identity} in {env_file} to keep it)"
        )  # fmt: skip
        messages.append(("say", f"the containers run as {identity}, from {where}"))
        try:
            detected = detect(None)
        except RuntimeError:
            detected = identity
        if detected.split(":")[0] != identity.split(":")[0]:
            mode = "rootless" if detected == "0:0" else "rootful"
            messages.append(("warn", f"  this Docker daemon looks {mode}, where {detected} would write as you"))
    if recorded == identity:
        return messages
    if recorded == ":":
        messages.append(("say", f"the containers run as {identity}, which writes as you on this Docker daemon"))
    elif recorded.split(":")[0] == identity.split(":")[0]:
        messages.append(("say", f"the containers' group changes from {recorded.split(':')[1]} to "
                                f"{identity.split(':')[1]}, your login group"))  # fmt: skip
    else:
        messages.append(("warn", f"the containers were set to run as {recorded}, which does not write as you on this "
                                 "Docker daemon (it switched between rootful and rootless, RUN_AS changed, or .env "
                                 f"was edited); they now run as {identity}"))  # fmt: skip
    uid, gid = identity.split(":")
    set_env(env_file, "MEDIA_CONTAINER_UID", uid)
    set_env(env_file, "MEDIA_CONTAINER_GID", gid)
    return messages


# --- The workspace ------------------------------------------------------------------------------------------------

#: The uid that owns a path, not following a final symlink. Tests pass their own.
Owner = Callable[[Path], int]


def owner_of(path: Path) -> int:
    return path.lstat().st_uid


def is_system_or_home_folder(path: Path, home: Path | None) -> bool:
    """``/``, a standard system folder, a home folder, or a folder a home folder lies in."""
    if str(path) in SYSTEM_FOLDERS or str(path).startswith("/usr/"):
        return True
    return home is not None and (path == home or path in home.parents)


def _is_folder(path: Path) -> bool:
    """A real folder, not a symlink to one; False where this user may not even look."""
    try:
        return path.is_dir() and not path.is_symlink()
    except OSError:
        return False


def _folders_in(path: Path) -> list[Path]:
    try:
        return sorted(child for child in path.iterdir() if _is_folder(child))
    except OSError:
        return []


def foreign_folders(workspace: Path, uid: int, owner: Owner = owner_of) -> list[Path]:
    """The folders the containers write into that another user owns, outermost first.

    That is the workspace itself, ``inputs/`` (the demo UI's uploads land there), the artifact store with the folders
    in it and in its ``.provenance/``, and ``.media-mcp/`` with its folders: the depth media-processing's own startup
    check covers, where a folder Docker or another run made would sit; below them media-processing makes its own.
    Files are left out: an input video another user owns is only read, and a published artifact is never written
    again. Below a foreign folder nothing more is listed, since one ``chown -R`` covers it. A foreign workspace is
    listed alone: what it holds may not even be readable, and once it is this user's, the next run looks inside.
    """
    if owner(workspace) != uid:
        return [workspace]
    found: list[Path] = []

    def check(path: Path, depth: int) -> None:
        if owner(path) != uid:
            found.append(path)
            return
        for child in _folders_in(path) if depth else ():
            check(child, depth - 1)

    for name, depth in (("inputs", 0), ("artifacts", 1), (".media-mcp", 1)):
        if _is_folder(workspace / name):
            check(workspace / name, depth)
    provenance = workspace / "artifacts" / ".provenance"
    if _is_folder(provenance) and not {provenance, provenance.parent} & set(found):
        for child in _folders_in(provenance):
            check(child, 0)
    return found


def _ownership_refusal(workspace: Path, foreign: list[Path], owner: Owner) -> Refusal:
    me = f"{os.getuid()}:{acquisition_identity.login_gid()}"
    shown = foreign[:5]
    named = "\n".join(f"         {path} (uid {owner(path)})" for path in shown)
    if len(foreign) > len(shown):
        named += f"\n         and {len(foreign) - len(shown)} more"
    commands = "\n".join(
        f"         sudo chown {me} {shlex.quote(str(path))}"
        if path == workspace
        else f"         sudo chown -R {me} {shlex.quote(str(path))}"
        for path in foreign
    )
    return Refusal(
        f"the media workspace has folders the containers write into that another user owns:\n{named}\n"
        "       Docker made them for a mount, or an earlier run as another user did. Give them back to this user:\n"
        f"{commands}\n"
        "       (docs/troubleshooting.md shows a way without sudo under rootless Docker), then run this again."
    )


def prepare_workspace(
    facts: ComposeFacts,
    *,
    uid: int,
    home: Path | None,
    owner: Owner = owner_of,
) -> Path:
    """Create every folder Compose mounts, as this user, and refuse a workspace the containers could not write.

    Returns the workspace, as Compose resolves it.
    """
    workspace = facts.mount_source("media-processing", "/workspace")
    models = facts.mount_source("media-processing", "/models")
    # The real folder: a symlink given as the workspace is followed, as the bind mount follows it.
    real = Path(os.path.realpath(workspace))
    if is_system_or_home_folder(real, home):
        raise Refusal(
            f"MEDIA_WORKSPACE_HOST_PATH names {workspace}, a system or home folder, which the containers would mount "
            "read-write. Set it in mcp-servers/.env to a folder of its own (by default ./media-processing/.workspace), "
            "then run this again."
        )
    wanted = [real / folder for folder in MOUNTED_FOLDERS] + [models]
    for folder in wanted:
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass  # a folder that cannot be made inside a foreign one is explained just below
    foreign = foreign_folders(real, uid, owner)
    if foreign:
        raise _ownership_refusal(real, foreign, owner)
    for folder in wanted:
        if not folder.is_dir():
            raise Refusal(f"cannot create {folder} as this user, and the containers mount it.")
    return workspace


def sync_demo_env(demo_env: Path, workspace: Path, mcp_env: Path) -> bool:
    """Keep the demo UI's .env pointing at the same workspace, as the same user, as the MCP servers.

    The demo also writes the workspace (uploads into inputs/), so it has to run as the same user; and its compose file
    reads these from its own .env, so a `docker compose up -d` there sees them. Compose expands `$` in .env, so the
    path's is written as `$$`. Returns whether anything changed; a missing file is left missing.
    """
    if not demo_env.is_file():
        return False
    mcp = read_env(mcp_env)
    wanted = {
        "MEDIA_WORKSPACE_HOST_PATH": str(workspace).replace("$", "$$"),
        "MEDIA_CONTAINER_UID": mcp.get("MEDIA_CONTAINER_UID", ""),
        "MEDIA_CONTAINER_GID": mcp.get("MEDIA_CONTAINER_GID", ""),
    }
    current = read_env(demo_env)
    changed = [name for name, value in wanted.items() if current.get(name) != value]
    for name in changed:
        set_env(demo_env, name, wanted[name])
    return bool(changed)


# --- Ports --------------------------------------------------------------------------------------------------------


def port_holder(port: int, runner: Runner = run) -> str:
    """Who listens on a port, as ``ss`` names it (``users:(("name",pid=N,...))``), or "" when nobody does."""
    done = runner(["ss", "-ltnpH", f"sport = :{port}"])
    for line in done.stdout.splitlines():
        if line.strip():
            return line.split("users:", 1)[-1] if "users:" in line else line.strip()
    return ""


def our_published_ports(runner: Runner = run) -> set[int]:
    """The host ports this Compose project already publishes: not ports to dodge, since it is about to reuse them."""
    done = runner(["docker", "compose", "ps", "--format", "json"])
    if done.returncode != 0:
        raise Refusal(
            "cannot ask Docker which ports this project already publishes, so choosing one would be a guess. Start "
            "the daemon, or add yourself to the docker group, then run this again."
        )
    ports: set[int] = set()
    for line in done.stdout.splitlines():
        if line.strip():
            for publisher in json.loads(line).get("Publishers") or []:
                if publisher.get("PublishedPort"):
                    ports.add(int(publisher["PublishedPort"]))
    return ports


def next_free_port(start: int, taken: Callable[[int], bool], reserved: set[int]) -> int:
    """The first port at or above ``start`` that nothing holds and that is not reserved for another server."""
    port = start
    while taken(port) or port in reserved:
        port += 1
    return port


def held_by_another(runner: Runner = run) -> Callable[[int], bool]:
    """Whether something other than this Compose project listens on a port."""
    ours = our_published_ports(runner)

    def held(port: int) -> bool:
        return port not in ours and bool(port_holder(port, runner))

    return held


def choose_ports(pairs: Sequence[tuple[str, int]], runner: Runner = run) -> list[tuple[str, int]]:
    """A free port per setting, none given twice: none is bound until Compose starts, so each pick reserves its port.

    Otherwise, with 8765 and 8766 both held, media-processing and media-curation would each find 8767 free, and
    Compose would fail to bind the second.
    """
    taken = held_by_another(runner)
    chosen: list[tuple[str, int]] = []
    for setting, default in pairs:
        chosen.append((setting, next_free_port(default, taken, {port for _, port in chosen})))
    return chosen


def check_ports(env_file: Path, load: Callable[[], ComposeFacts], runner: Runner = run) -> dict[str, int]:
    """The three servers' ports as Compose publishes them, refusing two servers on one port.

    An .env written before media-curation existed has no MEDIA_CURATION_PORT; it gets one the others do not use.
    """
    facts = load()
    if not read_env(env_file).get("MEDIA_CURATION_PORT"):
        reserved = {facts.published_port(service, setting) for setting, service in PORT_SETTINGS.items()
                    if setting != "MEDIA_CURATION_PORT"}  # fmt: skip
        set_env(env_file, "MEDIA_CURATION_PORT", str(next_free_port(8766, held_by_another(runner), reserved)))
        facts = load()
    ports = {setting: facts.published_port(service, setting) for setting, service in PORT_SETTINGS.items()}
    seen: dict[int, str] = {}
    for setting, port in ports.items():
        if port in seen:
            raise Refusal(
                f"{setting} and {seen[port]} are both set to port {port} in .env. Set one of them to a free port, "
                "then run this again."
            )
        seen[port] = setting
    return ports


# --- Command line -------------------------------------------------------------------------------------------------

_STYLE = {"say": "\033[0;36m", "warn": "\033[1;33m", "die": "\033[0;31m"}


def _print(level: str, text: str, tag: str) -> None:
    print(f"{_STYLE[level]}[{tag}]\033[0m {text}", file=sys.stderr)


def main(argv: Sequence[str] | None = None, environ: Mapping[str, str] = os.environ) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n", 1)[0])
    parser.add_argument("--tag", default="up", help="the label on each message line")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("container-identity")
    reconcile = commands.add_parser("reconcile-identity")
    reconcile.add_argument("env_file", type=Path)
    choose = commands.add_parser("choose-ports")
    choose.add_argument("pairs", nargs="+", metavar="NAME:DEFAULT")
    prepare = commands.add_parser("prepare-workspace")
    prepare.add_argument("--demo-env", type=Path)
    ports = commands.add_parser("check-ports")
    ports.add_argument("env_file", type=Path)
    arguments = parser.parse_args(argv)
    home = Path(os.path.realpath(environ["HOME"])) if environ.get("HOME") else None
    try:
        if arguments.command == "container-identity":
            print(detect_identity(environ.get(acquisition_identity.RUN_AS_VARIABLE) or None))
        elif arguments.command == "reconcile-identity":
            for level, text in reconcile_identity(arguments.env_file, environ.get("RUN_AS") or None):
                _print(level, text, arguments.tag)
        elif arguments.command == "choose-ports":
            pairs = [(name, int(default)) for name, _, default in (pair.partition(":") for pair in arguments.pairs)]
            for setting, port in choose_ports(pairs):
                print(f"{setting}={port}")
        elif arguments.command == "prepare-workspace":
            workspace = prepare_workspace(ComposeFacts.load(), uid=os.getuid(), home=home)
            absolute = Path(os.path.abspath(workspace))
            if arguments.demo_env and sync_demo_env(arguments.demo_env, absolute, Path(".env")):
                restart = "(cd ui/demo && docker compose up -d)"
                notice = f"{arguments.demo_env} follows the MCP servers' workspace and user; restart a running demo UI"
                _print("say", f"{notice} to apply it: {restart}", arguments.tag)
            print(workspace)
        else:
            for setting, port in check_ports(arguments.env_file, ComposeFacts.load).items():
                print(f"{setting}={port}")
    except RuntimeError as error:  # acquisition.identity's "cannot tell the daemon's mode"
        _print("die", str(error), arguments.tag)
        return 2
    except OSError as error:  # a folder or file this user may not read or write
        _print("die", f"{error.strerror or error}: {error.filename or ''}".rstrip(": "), arguments.tag)
        return 2
    except Refusal as refusal:
        _print("die", str(refusal), arguments.tag)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
