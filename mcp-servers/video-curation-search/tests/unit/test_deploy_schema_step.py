"""deploy.sh applies the schema before it installs the release, and a release must never roll out
against a database the schema step did not accept. The real script runs here against stand-in kubectl
and helm binaries, so what is asserted is the script's own control flow rather than a copy of it.

The schema step is sql/apply_schema.sh, run inside the database pod: it applies schema.sql to an
empty database, skips one whose recorded checksum matches, and fails for a differing checksum or a
database holding the schema's objects without one. Those branches run against a real database in
tests/integration/test_schema_baseline.py; here, any failure of the step must stop the deploy.
"""

import os
import subprocess
from pathlib import Path

import pytest
import yaml

_DEPLOY_SH = Path(__file__).parents[2] / "deploy.sh"

_KUBECTL = """#!/usr/bin/env bash
echo "kubectl $*" >> "$CALLS"
case "$1 $2" in
  "get pod") [[ -n "$PG_POD" ]] && printf '%s' "$PG_POD" || exit 1 ;;
  "get secret") printf '%s' "cGFzc3dvcmQ=" ;;
  "get deploy") printf '%s' "gateway-key" ;;
esac
if [[ "$1" == "exec" ]]; then
  [[ -n "$APPLY_OUTPUT" ]] && echo "$APPLY_OUTPUT" >&2
  exit "${APPLY_EXIT:-0}"
fi
exit 0
"""

_HELM = """#!/usr/bin/env bash
echo "helm $*" >> "$CALLS"
"""


def _deploy(
    tmp_path: Path,
    *,
    pg_pod: str,
    apply_exit: int = 0,
    apply_output: str = "",
    extra_env: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess, list[str]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in {"kubectl": _KUBECTL, "helm": _HELM}.items():
        stub = bin_dir / name
        stub.write_text(body)
        stub.chmod(0o755)
    calls = tmp_path / "calls"
    calls.touch()
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "SKIP_BUILD": "true",
        "CALLS": str(calls),
        "PG_POD": pg_pod,
        "APPLY_EXIT": str(apply_exit),
        "APPLY_OUTPUT": apply_output,
        **(extra_env or {}),
    }
    result = subprocess.run(
        ["bash", str(_DEPLOY_SH)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return result, calls.read_text().splitlines()


def _helm_ran(calls: list[str]) -> bool:
    return any(call.startswith("helm upgrade") for call in calls)


def test_the_apply_script_and_the_schema_are_copied_into_the_pod_and_run_there(tmp_path):
    result, calls = _deploy(tmp_path, pg_pod="pgvector-0")

    assert result.returncode == 0, result.stderr
    copies = [call for call in calls if call.startswith("kubectl cp")]
    assert any("sql/schema.sql pgvector/pgvector-0:" in call for call in copies)
    assert any("sql/apply_schema.sh pgvector/pgvector-0:" in call for call in copies)
    exec_call = next(call for call in calls if call.startswith("kubectl exec"))
    assert " -- bash /tmp/video-curation-search-apply-schema.sh /tmp/video-curation-search-schema.sql " in exec_call
    assert exec_call.endswith("-U agentuser -d agentdb")
    assert _helm_ran(calls)


def test_the_schema_step_runs_before_the_release(tmp_path):
    _, calls = _deploy(tmp_path, pg_pod="pgvector-0")

    exec_index = next(i for i, call in enumerate(calls) if call.startswith("kubectl exec"))
    helm_index = next(i for i, call in enumerate(calls) if call.startswith("helm upgrade"))
    assert exec_index < helm_index


@pytest.mark.parametrize(
    "apply_output",
    [
        "schema.sql differs from the baseline this database was created with; recreate the database",
        'psql:/tmp/video-curation-search-schema.sql:12: ERROR:  relation "source_asset" already exists',
    ],
)
def test_a_refused_schema_step_stops_the_deploy_before_the_release(tmp_path, apply_output):
    result, calls = _deploy(tmp_path, pg_pod="pgvector-0", apply_exit=1, apply_output=apply_output)

    assert result.returncode != 0
    assert apply_output in result.stderr
    assert "Applying the schema in pod 'pgvector-0' failed" in result.stderr
    assert not _helm_ran(calls)


def test_no_database_pod_stops_the_deploy_instead_of_skipping_the_schema(tmp_path):
    result, calls = _deploy(tmp_path, pg_pod="")

    assert result.returncode != 0
    assert "No pgvector pod found in namespace 'pgvector'" in result.stderr
    assert not any(call.startswith("kubectl exec") for call in calls)
    assert not _helm_ran(calls)


def _helm_upgrade(calls: list[str]) -> str:
    return next(call for call in calls if call.startswith("helm upgrade"))


def test_the_release_is_a_cluster_ip_service_by_default(tmp_path):
    result, calls = _deploy(tmp_path, pg_pod="pgvector-0")

    assert result.returncode == 0, result.stderr
    upgrade = _helm_upgrade(calls)
    assert "--set service.type=ClusterIP" in upgrade
    assert "nodePort" not in upgrade
    assert not any("get svc" in call or "get nodes" in call for call in calls)
    assert "NodePort" not in result.stdout


def test_a_node_port_is_set_only_when_asked_for(tmp_path):
    result, calls = _deploy(
        tmp_path,
        pg_pod="pgvector-0",
        extra_env={"SERVICE_TYPE": "NodePort", "NODE_PORT": "30999"},
    )

    assert result.returncode == 0, result.stderr
    upgrade = _helm_upgrade(calls)
    assert "--set service.type=NodePort" in upgrade
    assert "--set service.nodePort=30999" in upgrade


def test_an_unknown_service_type_stops_the_deploy_before_anything_runs(tmp_path):
    result, calls = _deploy(tmp_path, pg_pod="pgvector-0", extra_env={"SERVICE_TYPE": "LoadBalancer"})

    assert result.returncode != 0
    assert "SERVICE_TYPE must be ClusterIP or NodePort; got 'LoadBalancer'" in result.stderr
    assert calls == []


def _compose_services() -> dict:
    compose = yaml.safe_load((Path(__file__).parents[3] / "docker-compose.yaml").read_text())
    assert isinstance(compose, dict), "docker-compose.yaml is not a YAML mapping"
    return compose["services"]


def test_the_compose_schema_container_runs_the_same_apply_script():
    """The Compose stack applies the schema through its own one-shot container, and the server there
    waits only for that container to exit successfully."""
    services = _compose_services()
    service = services["video-curation-search-schema"]

    assert "./video-curation-search/sql:/schema:ro" in service["volumes"]
    assert service["entrypoint"][:3] == ["bash", "/schema/apply_schema.sh", "/schema/schema.sql"]
    server = services["video-curation-search"]
    assert server["depends_on"]["video-curation-search-schema"] == {
        "condition": "service_completed_successfully",
    }


@pytest.mark.parametrize("name", sorted(_compose_services()))
def test_every_compose_service_runs_least_privileged(name):
    """Each container drops every capability, cannot gain more, and cannot write its root filesystem:
    what the Helm charts' securityContext states, and what Coverity's container checkers require."""
    service = _compose_services()[name]

    assert service["cap_drop"] == ["ALL"]
    assert "cap_add" not in service
    assert "no-new-privileges:true" in service["security_opt"]
    assert service["read_only"] is True
