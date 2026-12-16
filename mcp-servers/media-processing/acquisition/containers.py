# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The two container phases: the export that fetches, and the describe that measures.

Everything that decides what `docker run` is handed lives here — the argv a recipe names, the proxy
configuration the containers inherit, and the bounds each phase runs under. The program the describe
phase executes and the contract its output is validated against are `descriptions`; what a
description *means* for a candidate profile is `candidates`.

The one exception is **which user they run as**, which is `identity`: `make serve-http` starts a
container needing the same answer for the same reason, and one rule with two callers may not have two
definitions. Both commands here take that value as an argument, so building an argv asks nothing of a
daemon.
"""

import os
import re
import subprocess  # nosec B404 - runs docker with fixed argv lists, no shell
from pathlib import Path

from acquisition.catalog import pinned_compatibility
from acquisition.descriptions import DESCRIBE_PROGRAM, ModelDescription
from acquisition.identity import container_identity
from acquisition.recipes import AcquisitionRecipe

#: Where the export container sees its two writable directories, and the token a recipe uses to name
#: the first one without hard-coding a container path in committed catalog data.
CONTAINER_MODELS_PATH = "/build-models"
CONTAINER_HOME = "/build-home"
CONTAINER_CANDIDATE = "/candidate"
CONTAINER_TOOLS = "/opt/intel/dlstreamer"
MODELS_TOKEN = "{models}"

#: Forwarded into the export container when the invoking environment sets them, in both spellings,
#: because a container inherits nothing from a daemon that has a proxy configured and this is the one
#: phase that fetches. Only names actually set are passed: an empty value would be honoured as one.
PROXY_VARIABLES = tuple(name for base in ("http_proxy", "https_proxy", "no_proxy") for name in (base, base.upper()))

#: A per-source download script builds a virtual environment and may pull PyTorch, so the export
#: bound is in tens of minutes. Reading one already-exported network is quick.
EXPORT_TIMEOUT_SECONDS = 3600
DESCRIBE_TIMEOUT_SECONDS = 300

#: Every container this package starts is named, because **`--rm` does not survive a timeout**. A
#: `subprocess` timeout SIGKILLs the `docker` *client*; the container keeps running with the build
#: root still bound and its network intact, and `--rm` fires only when it exits on its own — so a
#: re-run has two writers in one directory and `candidate_files`' "exactly one `.xml`" reads a
#: half-written pair. `Makefile`'s containerised pytest layers already carry the fix: a name, a
#: leading force-remove for whatever a killed run left behind, and removal on every exit path.
EXPORT_CONTAINER_PREFIX = "media-mcp-export"
DESCRIBE_CONTAINER_PREFIX = "media-mcp-describe"


def build_directories(build_root: Path) -> tuple[Path, Path]:
    """The two directories the export container writes: the models tree and a throwaway `$HOME`."""
    return build_root / "models", build_root / "home"


def engine_argv(recipe: AcquisitionRecipe) -> list[str]:
    if not recipe.arguments:
        raise RuntimeError(f"{recipe.profile_id}: a container engine needs an argument vector")
    script, *rest = recipe.arguments
    interpreter = "python3" if script.endswith(".py") else "bash"
    substituted = [CONTAINER_MODELS_PATH if argument == MODELS_TOKEN else argument for argument in rest]
    return [interpreter, f"{CONTAINER_TOOLS}/{script}", *substituted]


#: The `user:password@` of a URL, which a proxy variable may carry and a printed command must not.
_URL_CREDENTIALS = re.compile(r"(?<=://)[^/@\s]+@")


def printable_command(command: list[str]) -> str:
    """`command` as one line for the log, with any credentials in a URL replaced by `***`."""
    return " ".join(_URL_CREDENTIALS.sub("***@", argument) for argument in command)


def forwarded_proxy_arguments() -> list[str]:
    """`--env` pairs for every proxy variable the invoking environment sets, and no others."""
    return [
        argument
        for name in PROXY_VARIABLES
        if os.environ.get(name)
        for argument in ("--env", f"{name}={os.environ[name]}")
    ]


def export_container_name(recipe: AcquisitionRecipe) -> str:
    return f"{EXPORT_CONTAINER_PREFIX}-{recipe.profile_id}"


def describe_container_name(network: Path) -> str:
    return f"{DESCRIBE_CONTAINER_PREFIX}-{network.stem}"


def run_in_named_container(
    command: list[str], *, name: str, timeout: int, capture_output: bool = False
) -> subprocess.CompletedProcess[str]:
    """Run one `docker run` bracketed by force-removals of the name it carries.

    The leading removal clears whatever an earlier killed run left holding that name; the trailing one
    runs on every exit path, including the timeout that kills the client rather than the container.
    Neither removal's own result is checked: "no such container" is the normal case for both.
    """
    _force_remove(name)
    try:
        return subprocess.run(
            command,
            check=False,
            timeout=timeout,
            capture_output=capture_output,
            text=capture_output,
        )
    finally:
        _force_remove(name)


def _force_remove(name: str) -> None:
    subprocess.run(["docker", "rm", "--force", name], check=False, capture_output=True, text=True)


def docker_export_command(recipe: AcquisitionRecipe, build_root: Path, image: str, *, identity: str) -> list[str]:
    """Phase one. Networking is left at the daemon's default because this is the one phase that fetches.

    The identity is passed in rather than read here, so building a command asks nothing of a daemon:
    the argv is a decision the unit layer can pin on a host with no Docker at all.
    """
    models_root, home_root = build_directories(build_root)
    return [
        "docker",
        "run",
        "--rm",
        "--name",
        export_container_name(recipe),
        "--user",
        identity,
        # A container inherits no proxy from the daemon, so the one phase that fetches has to be told.
        *forwarded_proxy_arguments(),
        "--volume",
        f"{models_root}:{CONTAINER_MODELS_PATH}",
        "--volume",
        f"{home_root}:{CONTAINER_HOME}",
        "--env",
        f"MODELS_PATH={CONTAINER_MODELS_PATH}",
        "--env",
        f"HOME={CONTAINER_HOME}",
        "--workdir",
        CONTAINER_TOOLS,
        image,
        *engine_argv(recipe),
    ]


def docker_describe_command(network: Path, image: str, *, identity: str) -> list[str]:
    """Phase two. No network, and the candidate bytes are mounted read-only."""
    return [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--name",
        describe_container_name(network),
        # The same identity as the export, because this phase reads what that one wrote: a remap that
        # decided who owns the candidate bytes has to decide who can read them too.
        "--user",
        identity,
        "--volume",
        f"{network.parent}:{CONTAINER_CANDIDATE}:ro",
        image,
        "python3",
        "-c",
        DESCRIBE_PROGRAM,
        f"{CONTAINER_CANDIDATE}/{network.name}",
    ]


def export_candidate(recipe: AcquisitionRecipe, build_root: Path) -> Path:
    """Run the image's own download script and return the directory it produced."""
    if recipe.produces is None:
        raise RuntimeError(f"{recipe.profile_id}: a container engine must declare `produces`")
    models_root, home_root = build_directories(build_root)
    models_root.mkdir(parents=True, exist_ok=True)
    home_root.mkdir(parents=True, exist_ok=True)
    command = docker_export_command(recipe, build_root, pinned_compatibility().image, identity=container_identity())
    print(f"exporting {recipe.profile_id}: {printable_command(command)}")
    completed = run_in_named_container(command, name=export_container_name(recipe), timeout=EXPORT_TIMEOUT_SECONDS)
    if completed.returncode != 0:
        raise RuntimeError(f"{recipe.profile_id}: export failed with {completed.returncode}")
    produced = (models_root / recipe.produces).resolve()
    produced.relative_to(models_root.resolve())
    if not produced.is_dir():
        raise RuntimeError(f"{recipe.profile_id}: the export produced no {recipe.produces}")
    return produced


def describe_network(network: Path) -> ModelDescription:
    """Read the candidate's own metadata through the image's OpenVINO, and validate it here."""
    command = docker_describe_command(network, pinned_compatibility().image, identity=container_identity())
    completed = run_in_named_container(
        command,
        name=describe_container_name(network),
        timeout=DESCRIBE_TIMEOUT_SECONDS,
        capture_output=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"could not read {network.name}: {completed.stderr.strip()[-2000:]}")
    return ModelDescription.model_validate_json(completed.stdout)
