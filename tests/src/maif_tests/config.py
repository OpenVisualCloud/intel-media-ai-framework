# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Where the stack under test is: service URLs, the media-processing workspace, and installer secrets.

Every value comes from an explicit ``MAIF_*`` environment variable first, then from the ``.env`` files
``./installation.sh`` writes in the checkout, then from the installer's defaults. Nothing is discovered
through Docker, so the same configuration can point at a Compose, Kubernetes, or remote deployment.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

MCP_ENV = "mcp-servers/.env"
CONTROL_PLANE_ENV = "ui/control-plane/.env"
DEMO_ENV = "ui/demo/.env"
ENV_FILES = (MCP_ENV, CONTROL_PLANE_ENV, DEMO_ENV, "enterprise-agent-toolkit/docker/.env")
DEFAULT_WORKSPACE = "media-processing/.workspace"  # relative to mcp-servers/, as in docker-compose.yaml
SECRET_KEY_PARTS = ("KEY", "TOKEN", "SECRET", "PASS", "AUTH", "CRED")


@dataclass(frozen=True)
class Service:
    """One HTTP service of the stack."""

    name: str
    url: str
    health_path: str

    @property
    def mcp_url(self) -> str:
        return f"{self.url}/mcp"

    @property
    def override_env(self) -> str:
        return url_env(self.name)


@dataclass(frozen=True)
class _Spec:
    env_file: str
    port_key: str
    default_port: int
    health_path: str


# name -> where the installer records its port. URLs are http://127.0.0.1:<port> unless overridden.
SERVICES: Mapping[str, _Spec] = {
    "media-processing": _Spec(MCP_ENV, "MEDIA_PROCESSING_PORT", 8765, "/health"),
    "media-curation": _Spec(MCP_ENV, "MEDIA_CURATION_PORT", 8766, "/health"),
    "video-curation-search": _Spec(MCP_ENV, "VIDEO_SEARCH_PORT", 8000, "/health"),
    "control-plane": _Spec(CONTROL_PLANE_ENV, "IMF_CP_PORT", 8080, "/"),
    # Langflow is published on a fixed port (127.0.0.1:7860); ui/demo/.env records its full URL instead.
    "langflow": _Spec(DEMO_ENV, "", 7860, "/health"),
    "demo-ui": _Spec(DEMO_ENV, "DEMO_PORT", 5173, "/login"),
}


def url_env(service: str) -> str:
    """The environment variable that overrides ``service``'s base URL, e.g. ``MAIF_MEDIA_CURATION_URL``."""
    return "MAIF_" + service.upper().replace("-", "_") + "_URL"


def read_env_file(path: Path) -> dict[str, str]:
    """Parse a ``KEY=value`` file; the last assignment wins, quotes are stripped, a missing file is empty."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    values: dict[str, str] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key.strip()] = value.strip().strip("'\"")
    return values


@dataclass(frozen=True)
class StackConfig:
    """Resolved configuration of the stack under test."""

    checkout: Path
    services: Mapping[str, Service]
    workspace_inputs: Path
    langflow_api_key: str | None
    demo_password: str | None
    agent_tenant: str
    secrets: tuple[str, ...]

    @classmethod
    def load(cls, environ: Mapping[str, str] | None = None) -> StackConfig:
        env = os.environ if environ is None else environ
        checkout = Path(env.get("MAIF_CHECKOUT") or REPO_ROOT)
        files = {rel: read_env_file(checkout / rel) for rel in ENV_FILES}

        services: dict[str, Service] = {}
        for name, spec in SERVICES.items():
            url = env.get(url_env(name), "").strip()
            if not url and name == "langflow":
                url = files[DEMO_ENV].get("LANGFLOW_URL", "")
            if not url:
                port = files[spec.env_file].get(spec.port_key) or str(spec.default_port)
                url = f"http://127.0.0.1:{port}"
            services[name] = Service(name, url.rstrip("/"), spec.health_path)

        workspace = env.get("MAIF_WORKSPACE_DIR", "").strip()
        if workspace:
            workspace_root = Path(workspace)
        else:
            configured = Path(files[MCP_ENV].get("MEDIA_WORKSPACE_HOST_PATH") or DEFAULT_WORKSPACE)
            workspace_root = configured if configured.is_absolute() else checkout / "mcp-servers" / configured

        secrets = tuple(
            sorted(
                {
                    value
                    for values in files.values()
                    for key, value in values.items()
                    if len(value) >= 8 and any(part in key.upper() for part in SECRET_KEY_PARTS)
                },
                key=len,
                reverse=True,
            )
        )
        return cls(
            checkout=checkout,
            services=services,
            workspace_inputs=workspace_root / "inputs",
            langflow_api_key=env.get("MAIF_LANGFLOW_API_KEY") or files[DEMO_ENV].get("LANGFLOW_API_KEY") or None,
            demo_password=files[DEMO_ENV].get("IMF_DEMO_PASSWORD") or None,
            agent_tenant=files[DEMO_ENV].get("DEMO_TENANT") or "local",
            secrets=secrets,
        )
