"""The chart's deployment boundary: the Service is reachable only inside the cluster unless a local
test asks for a NodePort, readiness follows the database through /health, and liveness is a TCP check
so a database outage never restarts the pod.

Helm is not a test dependency, so the values are parsed and the templates are read as text.
"""

from pathlib import Path

import yaml

from search import search_server

_CHART = Path(__file__).parents[2] / "helm-chart"
_VALUES = yaml.safe_load((_CHART / "values.yaml").read_text())


def _template(name: str) -> str:
    return (_CHART / "templates" / name).read_text()


def test_the_service_defaults_to_cluster_ip():
    assert _VALUES["service"]["type"] == "ClusterIP"


def test_a_node_port_is_rendered_only_for_a_node_port_service():
    service = _template("service.yaml")

    assert '{{- if and (eq .Values.service.type "NodePort") .Values.service.nodePort }}' in service
    assert service.count("nodePort:") == 1


def test_liveness_is_a_tcp_check_on_the_served_port():
    liveness = _VALUES["livenessProbe"]

    assert liveness["tcpSocket"] == {"port": "http"}
    assert "httpGet" not in liveness


def test_readiness_calls_the_health_route():
    readiness = _VALUES["readinessProbe"]

    assert readiness["httpGet"] == {"path": "/health", "port": "http"}
    assert "tcpSocket" not in readiness


def test_readiness_gives_the_health_route_longer_than_its_own_database_timeout():
    assert _VALUES["readinessProbe"]["timeoutSeconds"] > search_server._PROBE_TIMEOUT_S


def test_each_probe_is_rendered_from_its_values_whatever_its_handler():
    deployment = _template("deployment.yaml")

    for probe in ("livenessProbe", "readinessProbe"):
        assert f'{{{{- toYaml (omit .Values.{probe} "enabled") | nindent 12 }}}}' in deployment
    assert "httpGet:" not in deployment
