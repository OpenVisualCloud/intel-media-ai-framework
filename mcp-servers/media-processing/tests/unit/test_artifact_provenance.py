# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

import os
from hashlib import sha256
from pathlib import PurePosixPath

import pytest

from media_mcp.artifacts.provenance import ArtifactOrigin, ArtifactProvenance
from media_mcp.artifacts.workspace import (
    PROVENANCE_DIRECTORY,
    ArtifactPublication,
    ArtifactStoreError,
    WorkspaceArtifactStore,
)
from media_mcp.contracts.artifact import SourceTimeRange
from media_mcp.contracts.common import SourceIdentity
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity

ARTIFACT_BYTES = b"\xff\xd8\xff-a-frame-that-was-published"
RELATIVE_PATH = PurePosixPath("frames", "af_frame_0001.jpg")


def _context(workspace_root):
    workspace_root.mkdir(exist_ok=True)
    return LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )


def _origin() -> ArtifactOrigin:
    return ArtifactOrigin(
        artifact_id="af_frame_0001",
        media_type="image/jpeg",
        source_range=SourceTimeRange(start_ns=0, end_ns=33_333_333),
        source=SourceIdentity(
            uri="workspace://inputs/basketball.mp4",
            source_id=f"sha256:{'c2' * 32}",
            sha256="c2" * 32,
            size_bytes=48_221_904,
        ),
        tool_contract="sample_frames@0.1.0",
    )


async def _publish(store, context, *, origin=None, relative_path=RELATIVE_PATH):
    async with store.stage(context) as staged:
        staged.path.write_bytes(ARTIFACT_BYTES)
        return await store.finalize_many(
            context,
            (
                ArtifactPublication(
                    staged=staged,
                    relative_path=relative_path,
                    origin=origin or _origin(),
                ),
            ),
        )


@pytest.mark.security
@pytest.mark.anyio
async def test_publication_records_provenance_the_caller_could_not_forge(tmp_path) -> None:
    """The record combines what the tool declared with what the store measured.

    The checksum and size are the store's own measurement rather than values a caller passed, which
    is the whole reason a downstream result may cite them.
    """
    context = _context(tmp_path / "workspace")
    store = WorkspaceArtifactStore()

    (stored,) = await _publish(store, context)

    record_path = context.workspace_root / "artifacts" / PROVENANCE_DIRECTORY / "frames" / "af_frame_0001.jpg.json"
    record = ArtifactProvenance.model_validate_json(record_path.read_text(encoding="utf-8"))

    assert record.sha256 == f"sha256:{sha256(ARTIFACT_BYTES).hexdigest()}"
    assert record.size_bytes == len(ARTIFACT_BYTES)
    assert record.sha256 == f"sha256:{stored.sha256}"
    assert record.tool_contract == "sample_frames@0.1.0"
    assert record.source.source_id == f"sha256:{'c2' * 32}"

    reference = record.reference(RELATIVE_PATH)
    assert reference.uri == "workspace://artifacts/frames/af_frame_0001.jpg"
    assert reference.artifact_id == "af_frame_0001"
    assert reference.media_type == "image/jpeg"
    assert reference.source_range.start_ns == 0
    assert reference.source_range.end_ns == 33_333_333
    assert reference.access_class == "workspace"


@pytest.mark.anyio
async def test_publication_is_still_one_transaction_with_provenance(tmp_path) -> None:
    """A failure recording provenance publishes no artifact.

    Seeded by making the provenance directory a regular file, so opening it as a directory fails
    after the artifact link already exists. Without rollback the bytes would be readable while
    nothing recorded where they came from, which is the state the read path must never see.
    """
    context = _context(tmp_path / "workspace")
    artifact_root = context.workspace_root / "artifacts"
    artifact_root.mkdir(parents=True)
    (artifact_root / PROVENANCE_DIRECTORY).write_bytes(b"not a directory")
    store = WorkspaceArtifactStore()

    with pytest.raises(ArtifactStoreError):
        await _publish(store, context)

    assert not (artifact_root / "frames").exists() or list((artifact_root / "frames").iterdir()) == []


@pytest.mark.anyio
async def test_replaying_a_publication_leaves_one_provenance_record(tmp_path) -> None:
    """Republishing under the same identity is the idempotent replay the store already allows.

    The record is content-identical because the artifact id hashes everything that decided the
    bytes, so the second write has nothing to change and must not fail on the read-only first one.
    """
    context = _context(tmp_path / "workspace")
    store = WorkspaceArtifactStore()

    (first,) = await _publish(store, context)
    (second,) = await _publish(store, context)

    assert first == second
    record_directory = context.workspace_root / "artifacts" / PROVENANCE_DIRECTORY / "frames"
    assert [path.name for path in sorted(record_directory.iterdir())] == ["af_frame_0001.jpg.json"]


@pytest.mark.anyio
async def test_a_failed_provenance_write_leaves_no_record_to_block_a_retry(tmp_path, monkeypatch) -> None:
    """A record created but not written must not survive the rollback that removes its artifact.

    `O_EXCL` is what makes a replay cheap: an existing record is assumed to describe the same bytes,
    so it is not rewritten. That assumption breaks if a *partial* record can survive — the retry then
    finds a file, rewrites nothing, and publishes an artifact whose record cannot be parsed. The
    artifact is then permanently unreadable, which is worse than the failure that caused it.
    """
    context = _context(tmp_path / "workspace")
    store = WorkspaceArtifactStore()
    original_fdopen = os.fdopen

    def fail_the_record_write(file_descriptor, mode, *args, **kwargs):
        # Only the provenance write opens for writing; the replay checksum opens "rb".
        if mode == "wb":
            os.close(file_descriptor)
            raise OSError("injected provenance write failure")
        return original_fdopen(file_descriptor, mode, *args, **kwargs)

    monkeypatch.setattr(os, "fdopen", fail_the_record_write)
    with pytest.raises(ArtifactStoreError):
        await _publish(store, context)
    monkeypatch.undo()

    record_directory = context.workspace_root / "artifacts" / PROVENANCE_DIRECTORY / "frames"
    assert not record_directory.exists() or list(record_directory.iterdir()) == [], (
        "a record whose write failed must be removed, or O_EXCL blocks the retry forever"
    )

    # The retry is the point: it must publish bytes *and* a parsable record.
    (stored,) = await _publish(store, context)
    record = ArtifactProvenance.model_validate_json(
        (record_directory / "af_frame_0001.jpg.json").read_text(encoding="utf-8")
    )
    assert record.sha256 == f"sha256:{stored.sha256}"
