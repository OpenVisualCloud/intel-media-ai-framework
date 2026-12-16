# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The benchmark session: one run folder per pytest session (maif_bench.open_run), refused with exit 4 when the
host cannot be measured. Run the files in name order; each test is one measured block."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from maif_bench import Refused, media, open_run
from maif_bench.clients import call_ok, content_id
from maif_bench.results import Run

RESULTS = Path(__file__).resolve().parents[2] / "results"


@pytest.fixture(scope="session", name="run")
def run_fixture(stack, workspace) -> Iterator[Run]:  # noqa: ANN001  # maif_tests.plugin's Stack and Staging
    """One run folder. ``workspace`` holds maif_tests' stack lock for the session, so an e2e run never overlaps."""
    del workspace
    if os.environ.get("PYTEST_XDIST_WORKER"):
        pytest.exit("benchmarks run one block at a time: drop -n", returncode=4)
    root = Path(os.environ.get("MAIF_BENCH_RESULTS") or RESULTS)
    try:
        with open_run(stack, root, restart_stack=os.environ.get("MAIF_BENCH_RESTART_STACK") == "1") as r:
            yield r
    except Refused as refused:
        pytest.exit(f"maif_bench refused: {refused}", returncode=4)


@pytest.fixture(scope="session", name="clip")
def clip_fixture(run: Run) -> media.Clip:
    """The 90 s test clip: cache, then mirror, then download and ffmpeg cut, decoded-hash checked."""
    del run  # the clip is fetched only once a run is open
    return media.clip()


@pytest.fixture(scope="session", name="reference")
def reference_fixture(run: Run) -> None:
    """The clip's subtitles (the WER reference, film s 60-150), saved once for the index WER and the ASR WER."""
    if "curate.subtitles" not in run.saved:
        run.save("curate.subtitles", media.subtitles())


@pytest.fixture(scope="module", name="staged")
def staged_fixture(run: Run, clip: media.Clip, module_cleanup) -> media.Staged:  # noqa: ANN001  # maif_tests Cleanup
    """The clip copied into media-processing's workspace as maif-bench-<name>, removed after the module."""
    staged = media.stage(run.endpoints.config.workspace_inputs, clip, run.mcp("media-processing"))
    module_cleanup.add(f"remove workspace input {staged.name}", lambda: media.remove(staged))
    return staged


@pytest.fixture(name="fresh_clip")
def fresh_clip_fixture(run: Run, clip: media.Clip, cleanup) -> media.Staged:  # noqa: ANN001  # maif_tests Cleanup
    """The clip staged, and its asset deleted from the index first (no tenant: the product default the deployed
    flow searches); measure()'s quiet absorbs the index work the delete starts."""
    staged = media.stage(run.endpoints.config.workspace_inputs, clip, run.mcp("media-processing"))
    cleanup.add(f"remove workspace input {staged.name}", lambda: media.remove(staged))
    call_ok(run.mcp("video-curation-search", 120.0), "delete_content", {"content_id": content_id(staged.sha256)})
    return staged
