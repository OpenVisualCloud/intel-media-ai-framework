# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Different bytes under a published artifact name: refused, and reported as what it is.

The refusal itself is right, and `test_artifact_store.py` holds it. This file is about how the refusal
reaches callers. A repeated `sample_frames` request on 406x720 clips came back as
`ARTIFACT_WRITE_FAILED`, "The frame artifacts could not be written.", `retryable: true`, with nothing
logged. media-curation retried three times, and each retry met the same published bytes.

Whatever makes a tool's bytes differ (uninitialised memory, a clock in a header), the caller and the
operator need to see three things: different bytes already exist under this name, which name it is,
and that no retry can help.
"""

from pathlib import PurePosixPath

import pytest

from media_mcp.artifacts.provenance import ArtifactOrigin
from media_mcp.artifacts.workspace import ArtifactStoreError, WorkspaceArtifactStore
from media_mcp.contracts.artifact import SourceTimeRange
from media_mcp.contracts.common import SourceIdentity
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.pipelines.operation import OperationFailure

pytestmark = pytest.mark.anyio

FRAME = PurePosixPath("frames", "frm_0001.jpg")


def _origin() -> ArtifactOrigin:
    return ArtifactOrigin(
        artifact_id=FRAME.stem,
        media_type="image/jpeg",
        source_range=SourceTimeRange(start_ns=0, end_ns=1),
        source=SourceIdentity(
            uri="workspace://inputs/source.mp4",
            source_id=f"sha256:{'ab' * 32}",
            sha256="ab" * 32,
            size_bytes=1024,
        ),
        tool_contract="test_artifact_conflict@0.1.0",
    )


async def _conflict(tmp_path) -> ArtifactStoreError:
    """Publish one frame, then different bytes under the same name, and return what was raised."""
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace_root
    )
    store = WorkspaceArtifactStore()
    async with store.stage(context) as staged:
        staged.path.write_bytes(b"\xff\xd8 first process \xff\xd9")
        await store.finalize(context, staged, FRAME, _origin())
    with pytest.raises(ArtifactStoreError) as refused:
        async with store.stage(context) as staged:
            staged.path.write_bytes(b"\xff\xd8 second process \xff\xd9")
            await store.finalize(context, staged, FRAME, _origin())
    return refused.value


async def test_the_store_names_the_conflict_and_says_no_retry_can_fix_it(tmp_path) -> None:
    conflict = await _conflict(tmp_path)

    # Read the way the failure mapping reads it: an error that declares nothing is retryable.
    assert getattr(conflict, "retryable", True) is False
    # The workspace-relative name, never the absolute path: store errors reach callers verbatim, and
    # the absolute path describes the deployment, not the request.
    assert str(FRAME) in str(conflict)
    assert str(tmp_path) not in str(conflict)


async def test_a_tool_s_generic_write_failure_does_not_hide_a_conflict(tmp_path) -> None:
    """Every artifact tool hands the failure mapping its own generic sentence. A conflict must survive it."""
    conflict = await _conflict(tmp_path)

    failure = OperationFailure.artifact_write_error(conflict, "The frame artifacts could not be written.")

    assert failure.code == "ARTIFACT_WRITE_FAILED"
    assert failure.retryable is False
    assert str(FRAME) in failure.message
