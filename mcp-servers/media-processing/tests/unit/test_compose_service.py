# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The Compose service's configuration, held to what the server actually reads.

`mcp-servers/docker-compose.yaml` is the deployment, and the defects that cost the most in a deployment
are all of one kind: a value it sets that the server reads differently, or not at all. Each check here is
the cheapest one that would fail on a real defect —

- a `MEDIA_MCP_*` name no module reads, left behind after the setting it configured was removed;
- a directory variable naming a path the container does not mount, which the configuration boundary
  rejects at startup or, for the unvalidated staging root, silently writes into the read-only root;
- a listening port written in several places, where changing one leaves the healthcheck watching a port
  nothing binds.

None of this needs Docker: the compose file is data, and the server's configuration boundary is a
function.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from media_mcp import configuration
from media_mcp.configuration import ConfigurationError, ServerConfiguration

ROOT = Path(__file__).parents[2]
COMPOSE = ROOT.parent / "docker-compose.yaml"
ENV_EXAMPLE = ROOT.parent / ".env.example"
SERVICE = "media-processing"

#: `MEDIA_MCP_*` names, wherever they appear. The trailing `[A-Z0-9]` rejects a bare prefix, because prose
#: says `MEDIA_MCP_INFERENCE_*` when it means the family.
ENVIRONMENT_NAME = re.compile(r"\bMEDIA_MCP_[A-Z0-9_]*[A-Z0-9]\b")
#: `${NAME:-default}` / `${NAME-default}` / `${NAME}`: Compose interpolation, resolved to its default.
INTERPOLATION = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*(?::?-([^}]*))?\}")


def service() -> dict:
    loaded = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict), f"{COMPOSE} is not a YAML mapping"
    return loaded["services"][SERVICE]


def resolved(value: object) -> str:
    """A compose value with every interpolation at its default, as on a host with no overrides."""
    return INTERPOLATION.sub(lambda match: match.group(1) or "", str(value))


def default_environment() -> dict[str, str]:
    # A name without a value passes .env's value only when .env has one: with no overrides, it is unset.
    return {name: resolved(value) for name, value in service()["environment"].items() if value is not None}


def service_text() -> str:
    """The service's own block of the compose file, comments included; other services' blocks name
    `MEDIA_MCP_*` variables of their own (media-curation's `MEDIA_MCP_URL`)."""
    block = re.search(rf"^  {SERVICE}:\n(?:(?:    .*)?\n)+", COMPOSE.read_text(encoding="utf-8"), re.MULTILINE)
    assert block, f"no `{SERVICE}:` service block in {COMPOSE.name}"
    return block.group(0)


def mounts() -> list[str]:
    """Container paths the service mounts: its volumes' targets and its tmpfs paths."""
    # A volume in long syntax (a mapping, with `target`) or short (`source:target[:mode]`).
    targets = [
        resolved(entry["target"]) if isinstance(entry, dict) else resolved(entry).split(":")[1]
        for entry in service()["volumes"]
    ]
    targets += [resolved(entry).split(":")[0] for entry in service()["tmpfs"]]
    assert targets, "the service mounts nothing; these checks have stopped meaning anything"
    return targets


def known_environment_names() -> set[str]:
    """Every `MEDIA_MCP_*` name any module under `src/` reads.

    The whole tree, not just the configuration module: `MEDIA_MCP_SOURCE_STAGING_ROOT` is read straight
    from the environment by the source resolver and is deliberately not part of the validated
    configuration boundary, so a check scoped to that module would call a real variable dead.
    """
    names = {
        value
        for name, value in vars(configuration).items()
        if not name.startswith("_") and isinstance(value, str) and value.startswith("MEDIA_MCP_")
    }
    for module in (ROOT / "src").rglob("*.py"):
        names.update(ENVIRONMENT_NAME.findall(module.read_text(encoding="utf-8")))
    return names


def test_every_variable_the_deployment_names_is_one_the_server_reads() -> None:
    """A name the server does not read is dead configuration that reads as a feature.

    The service's block and the shared `.env.example` are scanned, including their comments: a comment
    naming a variable that no longer exists is how a stale one survives review, since the value and the
    prose explaining it are removed at different times.
    """
    known = known_environment_names()
    unknown: dict[str, set[str]] = {}
    for label, text in ((f"{COMPOSE.name} ({SERVICE})", service_text()), (ENV_EXAMPLE.name, ENV_EXAMPLE.read_text())):
        if extra := set(ENVIRONMENT_NAME.findall(text)) - known:
            unknown[label] = extra

    assert not unknown, f"these files name MEDIA_MCP_ variables no module under src/ reads: {unknown}"


def test_the_default_environment_starts_a_server(tmp_path: Path) -> None:
    """`docker compose up` with no overrides has to produce a server that starts.

    The mount points are created here and nothing else is, because that is what the service itself
    guarantees: the volumes and tmpfs it declares, and no directory inside them an operator was supposed
    to have prepared.
    """
    # Matched against the compose file's own values, never a substituted one: tmp_path lives under /tmp,
    # which the service also mounts, so matching a rewritten value would rewrite it a second time.
    compose_environment = default_environment()
    environment = dict(compose_environment)
    for mount in mounts():
        substitute = tmp_path / mount.lstrip("/")
        substitute.mkdir(parents=True, exist_ok=True)
        for name, value in compose_environment.items():
            if value == mount or value.startswith(f"{mount}/"):
                environment[name] = str(substitute) + value[len(mount) :]

    try:
        ServerConfiguration.from_environment(environment)
    except ConfigurationError as error:
        pytest.fail(f"the compose service's default environment cannot start a server: {error}")


def test_every_directory_variable_names_a_path_the_container_mounts() -> None:
    """A directory the deployment names but does not mount is a startup failure or a silent write.

    `MEDIA_MCP_SOURCE_STAGING_ROOT` is the one that fails silently: unvalidated at startup, so an unmounted
    value lands on the read-only root filesystem and surfaces as failed fetches rather than as a
    configuration error.
    """
    targets = mounts()
    unmounted = {
        name: value
        for name, value in default_environment().items()
        if name.endswith("_ROOT") and not any(value == mount or value.startswith(f"{mount}/") for mount in targets)
    }

    assert not unmounted, f"these variables name paths the service does not mount ({targets}): {unmounted}"


def test_one_listening_port_across_the_service() -> None:
    """The server's port, the published container port and the healthcheck's port are one number.

    They are written three times with no interpolation between them, so changing one leaves the
    healthcheck watching a port nothing binds, and the service is then permanently unhealthy with nothing
    saying why.
    """
    port = default_environment()["MEDIA_MCP_HTTP_PORT"]
    published = [resolved(entry).rpartition(":")[2] for entry in service()["ports"]]
    healthcheck = " ".join(service()["healthcheck"]["test"])

    assert published == [port], f"the service publishes container ports {published}, the server binds {port}"
    assert f"127.0.0.1:{port}/" in healthcheck, f"the healthcheck does not probe the port the server binds ({port})"
