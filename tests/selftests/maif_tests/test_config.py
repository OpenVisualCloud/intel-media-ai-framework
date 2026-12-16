# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""StackConfig: installer defaults, the installer's .env files, and MAIF_* overrides."""

from __future__ import annotations

from pathlib import Path

from maif_tests.config import StackConfig, read_env_file, url_env


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_installer_defaults_without_env_files(tmp_path: Path) -> None:
    cfg = StackConfig.load({"MAIF_CHECKOUT": str(tmp_path)})
    urls = {name: svc.url for name, svc in cfg.services.items()}
    assert urls == {
        "media-processing": "http://127.0.0.1:8765",
        "media-curation": "http://127.0.0.1:8766",
        "video-curation-search": "http://127.0.0.1:8000",
        "control-plane": "http://127.0.0.1:8080",
        "langflow": "http://127.0.0.1:7860",
        "demo-ui": "http://127.0.0.1:5173",
    }
    assert cfg.services["media-processing"].mcp_url == "http://127.0.0.1:8765/mcp"
    assert cfg.workspace_inputs == tmp_path / "mcp-servers/media-processing/.workspace/inputs"
    assert (cfg.langflow_api_key, cfg.agent_tenant, cfg.secrets) == (None, "local", ())


def test_ports_keys_and_workspace_from_installer_env_files(tmp_path: Path) -> None:
    _write(
        tmp_path / "mcp-servers/.env",
        "MEDIA_PROCESSING_PORT=9765\nVIDEO_SEARCH_PORT=9000\n"
        "MEDIA_WORKSPACE_HOST_PATH=./ws\nPOSTGRES_PASSWORD='pg-password-1'\n",
    )
    _write(tmp_path / "ui/control-plane/.env", "# comment\nIMF_CP_PORT=9080\n")
    _write(
        tmp_path / "ui/demo/.env",
        "LANGFLOW_URL=http://10.0.0.5:7860/\nLANGFLOW_API_KEY=old\n"
        "LANGFLOW_API_KEY=sk-demo-key-2\nDEMO_PORT=6173\nDEMO_TENANT=acme\n",
    )
    cfg = StackConfig.load({"MAIF_CHECKOUT": str(tmp_path)})
    assert cfg.services["media-processing"].url == "http://127.0.0.1:9765"
    assert cfg.services["video-curation-search"].url == "http://127.0.0.1:9000"
    assert cfg.services["media-curation"].url == "http://127.0.0.1:8766"
    assert cfg.services["control-plane"].url == "http://127.0.0.1:9080"
    assert cfg.services["langflow"].url == "http://10.0.0.5:7860"
    assert cfg.services["demo-ui"].url == "http://127.0.0.1:6173"
    assert cfg.workspace_inputs == tmp_path / "mcp-servers/ws/inputs"
    assert (cfg.langflow_api_key, cfg.agent_tenant) == ("sk-demo-key-2", "acme")
    assert set(cfg.secrets) == {"pg-password-1", "sk-demo-key-2"}


def test_maif_environment_overrides_win(tmp_path: Path) -> None:
    _write(tmp_path / "mcp-servers/.env", "MEDIA_CURATION_PORT=1\nMEDIA_WORKSPACE_HOST_PATH=/abs/ws\n")
    env = {
        "MAIF_CHECKOUT": str(tmp_path),
        url_env("media-curation"): "http://curation.example:80/",
        "MAIF_LANGFLOW_API_KEY": "from-env",
    }
    cfg = StackConfig.load(env)
    assert cfg.services["media-curation"].url == "http://curation.example:80"
    assert cfg.services["media-curation"].override_env == "MAIF_MEDIA_CURATION_URL"
    assert cfg.workspace_inputs == Path("/abs/ws/inputs")
    assert cfg.langflow_api_key == "from-env"
    explicit = StackConfig.load({**env, "MAIF_WORKSPACE_DIR": str(tmp_path / "w")})
    assert explicit.workspace_inputs == tmp_path / "w/inputs"


def test_read_env_file_missing_is_empty(tmp_path: Path) -> None:
    assert not read_env_file(tmp_path / "missing.env")
