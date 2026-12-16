# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Every tool that promises byte-identical artifacts has a case in the cross-process determinism test.

The store names artifacts from the request, so for these tools a repeat request works only if every
process publishes the same bytes. `tests/integration/test_artifact_determinism.py` proves that per
tool, and it found `chunk_video` breaking the promise. A tool that starts declaring
`reproducibility="deterministic"` and publishing artifacts, without a case there, fails here, on the
host, before anyone has to remember the integration test exists.
"""

import re
from pathlib import Path

from tests.integration.test_artifact_determinism import CASES

from media_mcp import pipelines

_PIPELINES = Path(pipelines.__file__).parent


def _deterministic_publishers() -> set[str]:
    """The tools whose module declares deterministic output and publishes through the artifact store."""
    tools = set()
    for module in _PIPELINES.glob("*.py"):
        source = module.read_text(encoding="utf-8")
        contract = re.search(r'^TOOL_CONTRACT = "([a-z_]+)@', source, re.MULTILINE)
        if contract and 'reproducibility="deterministic"' in source and "_artifact_store" in source:
            tools.add(contract.group(1))
    return tools


def test_every_deterministic_publisher_has_a_cross_process_case() -> None:
    covered = {case.values[0] for case in CASES}
    publishers = _deterministic_publishers()

    assert publishers, "the scan found no tool at all, so it is the scan that broke"
    assert publishers <= covered, f"no cross-process determinism case for {sorted(publishers - covered)}"
