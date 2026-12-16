# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""maif_bench.manifest offline: the recorded argv is the container's real one with secret flag values masked, and
the facts the design lists are there."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from hosttree import FakeHost

from maif_bench import manifest, stack


def _doc(path: str, args: list[str], cmd: list[str] | None = None) -> dict[str, Any]:
    labels = {"com.docker.compose.project": "mcp-servers", "com.docker.compose.service": "vllm-llm"}
    return {"Id": "i" * 64, "Name": "/vllm-llm", "Image": "sha256:i", "RestartCount": 0, "Path": path, "Args": args,
            "Config": {"Image": "vllm:1", "Labels": labels, "Env": [], "Cmd": cmd},
            "State": {"Running": True, "Pid": 0, "StartedAt": "2026-01-01T00:00:00Z"},
            "NetworkSettings": {"Ports": {}}}  # fmt: skip


def _manifest(tmp_path: Path, doc: dict[str, Any], perf_mode: str = "perf") -> tuple[str, dict[str, Any]]:
    roots = FakeHost(tmp_path / "host").roots
    found = stack.container(doc, roots)
    run = SimpleNamespace(
        dir=tmp_path, id="r", host=SimpleNamespace(absences=(), as_json=dict), perf_mode=perf_mode, facts={},
        features=manifest.features((found,), {"llm": SimpleNamespace(container=found.name)}, ()),
        measured=(found,), engines={},
    )  # fmt: skip
    manifest.write_start(cast(Any, run), SimpleNamespace(agent_tenant="local"), "c0ffee", False, ())
    text = (tmp_path / "manifest.json").read_text(encoding="utf-8")
    return text, json.loads(text)


def test_secret_flag_values_never_reach_the_manifest(tmp_path: Path) -> None:
    args = ["--api-key", "sk-x", "--auth-token=sk-y", "--port", "8000", "--no-auth", "--max-model-len", "4096"]
    text, data = _manifest(tmp_path, _doc("/usr/bin/serve", args))
    assert "sk-x" not in text and "sk-y" not in text
    argv = data["containers"][0]["argv"]
    assert argv[:2] == ["/usr/bin/serve", "--api-key"] and argv[3].startswith("--auth-token=")
    assert argv[4:] == ["--port", "8000", "--no-auth", "--max-model-len", "4096"]  # nothing else is hidden


def test_the_recorded_argv_is_dockers_path_and_args_not_only_cmd(tmp_path: Path) -> None:
    doc = _doc("/entry.sh", ["--deterministic"], cmd=None)  # a service with entrypoint: and no command:
    doc["Config"]["Cmd"] = None
    _, data = _manifest(tmp_path, doc)
    assert data["containers"][0]["argv"] == ["/entry.sh", "--deterministic"]


def test_the_perf_version_is_recorded_or_unknown(tmp_path: Path) -> None:
    _, data = _manifest(tmp_path, _doc("/x", []))
    assert data["perf_version"] == "unknown"


def test_the_perf_version_is_read_from_the_mode_text() -> None:
    assert manifest.perf_version("perf (perf version 6.8.12)") == "6.8.12"
    assert manifest.perf_version("sudo -n perf (perf version 6.8.12-1)") == "6.8.12-1"
    assert manifest.perf_version("absent: perf is not installed") == "unknown"


def test_deterministic_asks_the_flag_of_the_vllm_engines_only() -> None:
    """IMF_DETERMINISTIC sets --override-generation-config on vLLM engines; Florence-2 decodes greedily without it."""

    def box(name: str, image: str, argv: tuple[str, ...]) -> Any:
        return SimpleNamespace(name=name, service=name, env={}, image=image, argv=argv)

    flag = ("--override-generation-config", '{"temperature": 0}')
    llm, asr = box("llm", "vllm/vllm-openai-cpu:v0.28.0", flag), box("asr", "vllm/vllm-openai-cpu:v0.28.0", flag)
    florence = box("florence", "agentic-florence2:latest", ("uvicorn", "app:app"))
    engines = {r: SimpleNamespace(container=c.name) for r, c in (("llm", llm), ("asr", asr), ("vision", florence))}
    assert manifest.features(cast(Any, (llm, asr, florence)), engines, ())["deterministic"] is True
    sampled = box("asr", "vllm/vllm-openai-cpu:v0.28.0", ())
    engines["asr"] = SimpleNamespace(container="asr")
    assert manifest.features(cast(Any, (llm, sampled, florence)), engines, ())["deterministic"] is False
