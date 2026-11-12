"""The Kubernetes deployment's configuration, held to what the server actually reads.

Nothing exercised `chart/` or `deploy.sh` before this module, and the defects that cost the most were
all of one kind: a value the deployment sets that the server reads differently, or not at all. Each
check here is the cheapest one that would have failed on a real defect —

- a `MEDIA_MCP_MODEL_MANIFEST` no module has ever read, naming a profile deleted two commits earlier;
- a `MEDIA_MCP_MODEL_CACHE_ROOT` in the chart's defaults, which the configuration boundary requires to
  exist, so every `helm install` without a prepared host directory crash-looped;
- a listening port written in three places, where changing one leaves the probe watching a port nothing
  binds;
- a copy of the pinned base-image digest in `deploy.sh`, outside the gate that holds every other copy to
  one string, so a re-pin would leave it pulling the old image.

None of this needs a cluster, a container, or `helm`: the chart's values are data, and the server's
configuration boundary is a function. What it cannot cover is anything only a running cluster shows —
`kubectl`, containerd, and the Host header are all out of reach here, and `chart/README.md` records what
was established against a live deployment instead.
"""

from __future__ import annotations

import re

# Runs deploy.sh --help, this repository's own script, with fixed arguments.
import subprocess  # nosec B404
from pathlib import Path

import pytest
import yaml

from media_mcp import configuration
from media_mcp.configuration import ConfigurationError, ServerConfiguration

ROOT = Path(__file__).parents[2]
CHART = ROOT / "chart"
VALUES = CHART / "values.yaml"
DEPLOYMENT_TEMPLATE = CHART / "templates" / "deployment.yaml"
DEPLOY_SCRIPT = ROOT / "deploy.sh"
DOCKERFILE = ROOT / "deploy" / "Dockerfile"

#: `MEDIA_MCP_*` names that appear in the deployment, wherever they appear. The trailing `[A-Z0-9]`
#: rejects a bare prefix, because prose says `MEDIA_MCP_INFERENCE_*` when it means the family.
ENVIRONMENT_NAME = re.compile(r"\bMEDIA_MCP_[A-Z0-9_]*[A-Z0-9]\b")
#: Container paths the Deployment mounts. Read from the template rather than assumed, because a variable
#: naming a directory the pod has no mount for is exactly the failure this pairs with.
MOUNT_PATH = re.compile(r"^\s*mountPath:\s*(\S+)\s*$", re.MULTILINE)


def values() -> dict:
    loaded = yaml.safe_load(VALUES.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict), f"{VALUES} is not a YAML mapping"
    return loaded


def default_environment() -> dict[str, str]:
    return {entry["name"]: entry["value"] for entry in values()["env"]}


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


def test_every_variable_the_deployment_sets_is_one_the_server_reads() -> None:
    """A name the server does not read is dead configuration that reads as a feature.

    Both files are scanned, including their comments: a comment naming a variable that no longer exists
    is how the last one survived review, since the value and the prose explaining it were removed at
    different times.
    """
    known = known_environment_names()
    unknown: dict[str, set[str]] = {}
    for path in (VALUES, DEPLOY_SCRIPT):
        found = set(ENVIRONMENT_NAME.findall(path.read_text(encoding="utf-8")))
        if extra := found - known:
            unknown[str(path.relative_to(ROOT))] = extra

    assert not unknown, (
        f"these files name MEDIA_MCP_ variables that src/media_mcp/configuration.py does not define: {unknown}"
    )


def test_the_charts_default_environment_starts_a_server(tmp_path: Path) -> None:
    """`helm install` with no overrides has to produce a pod that runs.

    The mount points are created here and nothing else is, because that is the state the chart itself
    guarantees: the volumes it declares, and no directory an operator was supposed to have prepared. A
    variable requiring anything more than a mount point fails here rather than as a CrashLoopBackOff
    that names a path the reader never set.
    """
    mounts = MOUNT_PATH.findall(DEPLOYMENT_TEMPLATE.read_text(encoding="utf-8"))
    assert mounts, "no mountPath found in the Deployment template; this check has stopped meaning anything"

    # Matched against the chart's own values, never a substituted one: tmp_path lives under /tmp, which the
    # pod also mounts, so matching a rewritten value would rewrite it a second time.
    chart_environment = default_environment()
    environment = dict(chart_environment)
    for mount in mounts:
        substitute = tmp_path / mount.lstrip("/")
        substitute.mkdir(parents=True, exist_ok=True)
        for name, value in chart_environment.items():
            if value == mount or value.startswith(f"{mount}/"):
                environment[name] = str(substitute) + value[len(mount) :]

    try:
        ServerConfiguration.from_environment(environment)
    except ConfigurationError as error:
        pytest.fail(
            "the chart's default environment cannot start a server, so a bare `helm install`"
            f" CrashLoopBackOffs: {error}"
        )


def test_every_directory_variable_names_a_path_the_pod_mounts(tmp_path: Path) -> None:
    """A directory the deployment names but does not mount is a startup failure or a silent write.

    `MEDIA_MCP_SOURCE_STAGING_ROOT` is the one that fails silently: unvalidated at startup, so an unmounted
    value lands in the pod's own writable layer against a budget nothing declares, and surfaces as an
    evicted pod rather than as a configuration error.
    """
    mounts = MOUNT_PATH.findall(DEPLOYMENT_TEMPLATE.read_text(encoding="utf-8"))
    unmounted = {
        name: value
        for name, value in default_environment().items()
        if name.endswith(("_ROOT", "_CACHE_ROOT"))
        and not any(value == mount or value.startswith(f"{mount}/") for mount in mounts)
    }

    assert not unmounted, f"these variables name paths the Deployment does not mount ({mounts}): {unmounted}"


def test_one_listening_port_across_the_chart() -> None:
    """The container port, the Service's target, and the server's own port are one number.

    They are written three times with no templating between them, so changing one leaves a probe watching
    a port nothing binds — and the pod is then permanently not-ready with nothing saying why.
    """
    configured = values()
    port = str(configured["service"]["targetPort"])

    assert default_environment()["MEDIA_MCP_HTTP_PORT"] == port, (
        "MEDIA_MCP_HTTP_PORT and service.targetPort disagree, so the probes watch a port the server does not bind"
    )
    for entry in default_environment()["MEDIA_MCP_HTTP_ALLOWED_HOSTS"].split(","):
        assert entry.rpartition(":")[2] == port, (
            f"the default allowed host {entry!r} does not name the port the server binds ({port})"
        )


def test_the_deploy_script_keeps_no_copy_of_the_pinned_digest() -> None:
    """The pin lives in the Dockerfile, and `test_runtime_image_pin` holds every copy to one string.

    A digest in this script would sit outside that gate: a re-pin updates the Dockerfile and every scanned
    site, and the script goes on pulling the old image — which an offline build reports as a name it cannot
    resolve rather than as a stale pin.
    """
    digests = set(re.findall(r"sha256:[0-9a-f]{64}", DEPLOY_SCRIPT.read_text(encoding="utf-8")))

    assert not digests, f"deploy.sh names image digests directly ({digests}); read them from {DOCKERFILE.name} instead"


def test_the_deploy_script_help_prints_its_header_and_stops() -> None:
    """`--help` has to print the header block, not the script.

    It printed all 485 lines once, ending in raw shell, because a `sed` range terminated on
    `/^# ={10,}$/` — an interval expression a POSIX basic regular expression reads as literal characters,
    so the range never closed. The bound is what makes that visible; the shell-syntax check is what makes
    it unambiguous.
    """
    result = subprocess.run(
        ["bash", str(DEPLOY_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    lines = result.stdout.splitlines()

    assert 10 < len(lines) < 120, f"--help printed {len(lines)} lines; it should print the header block"
    assert "deploy.sh" in result.stdout, "--help does not name the script it documents"
    leaked = [line for line in lines if line.startswith(("set -", "if [[", "echo -e", "  local "))]
    assert not leaked, f"--help is printing shell source rather than prose: {leaked[:3]}"
