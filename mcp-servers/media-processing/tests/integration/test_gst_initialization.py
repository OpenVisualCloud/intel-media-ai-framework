# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A fresh server process whose first media calls overlap: every one of them must succeed.

Loading the GObject bindings and initializing GStreamer happen once per process, so the failures this
guards against live entirely in a process's first moment. Measured in the pinned image, two races hide
there. A thread whose bare `Gst.init` overlapped another's returned while the first was still loading
the registry, and its first element raised `MissingPluginError: No such element: filesrc`. And a thread
whose first `from gi.repository import ...` overlapped another's could be handed a namespace PyGObject
had not finished loading, and failed on `'gi.repository.GLib' object has no attribute 'Idle'`.

So the subject is a **fresh subprocess**: in this pytest process the bindings are already loaded by
whichever test ran first, and neither race can happen there at all. The calls go through two adapters'
public entry points, on the worker threads the adapters choose, all started in the same event-loop turn,
which is what the live demo's overlapping lanes do to a server that has just started.
"""

import ast
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

FIXTURE = Path(__file__).parents[1] / "media" / "h264-aac-2s.mp4"
SOURCE_ROOT = Path(__file__).parents[2] / "src" / "media_mcp"
CONCURRENT_FIRST_CALLS = 16
#: Each attempt is a new process, because the race exists only before the first call completes.
#: Measured in the pinned image: the `Gst.init` race failed 15 of 16 calls in the first attempt. The import
#: race, with `Gst.init` already serialized, failed 8 of 20 fresh processes under the child's GIL switch
#: interval, and each of three runs of this test caught it by its fifth attempt. At two in five, twelve
#: attempts miss it with a probability below one in 400.
FRESH_PROCESS_ATTEMPTS = 12
SECOND = 1_000_000_000

_CHILD = """
import json, sys
from pathlib import Path

import anyio

from media_mcp.pipelines.frames import frame_selection
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.pipelines.gst_frames import GstFrameSampler

# Switch threads as often as the interpreter allows, so the pure-Python import machinery interleaves.
sys.setswitchinterval(1e-6)
source, output_root, calls = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
selection = frame_selection(mode="interval", start_ns=0, end_ns={second}, interval_ns={second}, max_frames=1)
outcomes = [None] * calls


async def first_call(index):
    try:
        if index % 2:
            await GstPbutilsMediaDiscoverer().discover(source, 10)
        else:
            await GstFrameSampler().sample(
                source, (output_root / f"frame-{{index}}.jpg",), selection, 0, 64, 48, 10
            )
        outcomes[index] = "ok"
    except Exception as failure:
        outcomes[index] = f"{{type(failure).__module__}}.{{type(failure).__name__}}: {{failure}}"


async def main():
    async with anyio.create_task_group() as group:
        for index in range(calls):
            group.start_soon(first_call, index)


anyio.run(main)
print(json.dumps(outcomes))
""".format(second=SECOND)


def _fixture_is_the_committed_one() -> None:
    manifest = json.loads(FIXTURE.with_suffix(".json").read_text(encoding="utf-8"))
    assert sha256(FIXTURE.read_bytes()).hexdigest() == manifest["sha256"]


def _failed_first_calls(output_root: Path) -> list[str]:
    """Run one fresh process's overlapping first calls and return the ones that failed."""
    output_root.mkdir()
    child = subprocess.run(
        [sys.executable, "-c", _CHILD, str(FIXTURE), str(output_root), str(CONCURRENT_FIRST_CALLS)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert child.returncode == 0, child.stderr
    outcomes = json.loads(child.stdout.splitlines()[-1])
    assert len(outcomes) == CONCURRENT_FIRST_CALLS
    failures = [outcome for outcome in outcomes if outcome != "ok"]
    if not failures:
        assert sorted(path.name for path in output_root.iterdir()) == sorted(
            f"frame-{index}.jpg" for index in range(0, CONCURRENT_FIRST_CALLS, 2)
        )
    return failures


def test_concurrent_first_calls_in_a_fresh_process_all_build_their_elements(tmp_path) -> None:
    _fixture_is_the_committed_one()

    for attempt in range(FRESH_PROCESS_ATTEMPTS):
        failures = _failed_first_calls(tmp_path / f"attempt-{attempt}")
        assert failures == [], (
            f"fresh process {attempt + 1} of {FRESH_PROCESS_ATTEMPTS}: {len(failures)} of "
            f"{CONCURRENT_FIRST_CALLS} first calls failed:\n" + "\n".join(failures)
        )


_GSTGVA_CHILD = """
import importlib, json, sys

from media_mcp.pipelines.gst_support import initialize_gst

initialize_gst()
loaded = {name for name in sys.modules if name.startswith("gi.repository.")}
for module in sys.argv[1:]:
    importlib.import_module(module)
print(json.dumps(sorted({name for name in sys.modules if name.startswith("gi.repository.")} - loaded)))
"""


def _gstgva_modules_the_server_imports() -> set[str]:
    modules = set()
    for path in SOURCE_ROOT.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules.add(node.module)
    return {module for module in modules if module.split(".")[0] == "gstgva"}


def test_the_initializer_already_loaded_every_namespace_gstgva_imports() -> None:
    """`gstgva` imports namespaces of its own, which a source scan of this repository cannot see.

    Each one the initializer did not load would be loaded on an adapter's worker thread the first time
    that adapter imports `gstgva`, unlocked, and the import race would be back for that namespace.
    """
    modules = _gstgva_modules_the_server_imports()
    assert "gstgva" in modules, "the scan found no gstgva import, so it is reading the wrong tree"

    child = subprocess.run(
        [sys.executable, "-c", _GSTGVA_CHILD, *sorted(modules)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout.splitlines()[-1]) == []
