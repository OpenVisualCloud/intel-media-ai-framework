# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Running mcp-servers' host preparation from tests: up.sh with commands stubbed on PATH, and lib/host_setup.py."""

from __future__ import annotations

import importlib.util
import os
import subprocess  # nosec B404  # bash runs fixed scripts written by the tests
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

from maif_tests.config import REPO_ROOT

MCP = REPO_ROOT / "mcp-servers"

HOST_SETUP = MCP / "lib" / "host_setup.py"


def load_host_setup() -> ModuleType:
    """mcp-servers/lib/host_setup.py as a module: it is a script up.sh runs, not part of an installed package."""
    spec = importlib.util.spec_from_file_location("host_setup", HOST_SETUP)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def write_stub(folder: Path, name: str, script: str) -> None:
    """An executable ``folder/name`` running the ``sh`` ``script``, for a PATH that puts ``folder`` first."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("#!/bin/sh\n" + script, encoding="utf-8")
    (folder / name).chmod(0o755)


def run_bash(
    script: str,
    *,
    cwd: Path = MCP,
    stubs: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = 60,
) -> subprocess.CompletedProcess[str]:
    """Run ``script`` with bash, with ``stubs`` first on PATH.

    The settings up.sh and Compose read (``RUN_AS``, ``MEDIA_*``, ``COMPOSE_*``) are dropped from the caller's
    environment, so a developer's own cannot steer the run or point it at a real folder; ``env`` sets them. The
    timeout matters: a stub that answers wrongly can send a retry loop in the code under test round forever.
    """
    environment = {
        name: value
        for name, value in os.environ.items()
        if name != "RUN_AS" and not name.startswith(("MEDIA_", "COMPOSE_"))
    }
    environment.update(env or {})
    if stubs is not None:
        environment["PATH"] = f"{stubs}:{environment['PATH']}"
    return subprocess.run(  # nosec B603 B607  # bash with a script the test wrote
        ["bash", "-c", script], cwd=cwd, env=environment, capture_output=True, text=True, check=False, timeout=timeout
    )


#: ``ss -ltnpH "sport = :PORT"``: a listener line for every port in ``$TAKEN``, nothing for the rest. The filter is one
#: argument, and a port that did not parse is never taken: a stub that called every port taken would send up.sh's
#: search for a free port round forever.
SS_STUB = """port=${2##*:}
[ -n "$port" ] || exit 0
case " $TAKEN " in *" $port "*) echo "LISTEN 0 4096 127.0.0.1:$port 0.0.0.0:* users:((\\"other\\",pid=1,fd=3))" ;; esac
"""
