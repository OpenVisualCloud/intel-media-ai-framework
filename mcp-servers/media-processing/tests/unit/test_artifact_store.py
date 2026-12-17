# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

import errno
import logging
import os
from contextlib import AsyncExitStack
from hashlib import sha256
from pathlib import PurePosixPath
from threading import Event

import anyio
import pytest
from anyio import to_thread

from media_mcp.artifacts.provenance import ArtifactOrigin
from media_mcp.artifacts.workspace import (
    PROVENANCE_DIRECTORY,
    STAGING_DIRECTORY_MODE,
    ArtifactPublication,
    ArtifactRefusal,
    ArtifactStoreError,
    ArtifactUnreadableError,
    ArtifactUnwritableError,
    WorkspaceArtifactStore,
    grants_consumer_access,
)
from media_mcp.contracts.artifact import SourceTimeRange
from media_mcp.contracts.common import SourceIdentity
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.paths import PUBLISHED_DIRECTORY_MODE, PUBLISHED_FILE_MODE


def _origin(artifact_id: str) -> ArtifactOrigin:
    """A publication's declared origin. What it says is irrelevant to every test here.

    These tests are about the transaction, not about provenance, so the origin is the minimum a
    publication needs rather than a value any assertion reads.
    """
    return ArtifactOrigin(
        artifact_id=artifact_id,
        media_type="application/octet-stream",
        source_range=SourceTimeRange(start_ns=0, end_ns=1),
        source=SourceIdentity(
            uri="workspace://inputs/source.mp4",
            source_id=f"sha256:{'ab' * 32}",
            sha256="ab" * 32,
            size_bytes=1024,
        ),
        tool_contract="test_artifact_store@0.1.0",
    )


def _publication(staged, relative_path: PurePosixPath) -> ArtifactPublication:
    return ArtifactPublication(
        staged=staged,
        relative_path=relative_path,
        origin=_origin(relative_path.stem),
    )


@pytest.mark.security
@pytest.mark.anyio
async def test_artifact_finalization_cannot_escape_workspace_root(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    outside_root = tmp_path / "outside"
    artifact_root.mkdir(parents=True)
    outside_root.mkdir()
    (artifact_root / "audio").symlink_to(outside_root, target_is_directory=True)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    store = WorkspaceArtifactStore()

    with pytest.raises(ArtifactStoreError):
        async with store.stage(context) as staged:
            staged.path.write_bytes(b"RIFF-controlled-wave")
            await store.finalize(
                context,
                staged,
                PurePosixPath("audio", "artifact.wav"),
                _origin("artifact"),
            )

    assert list(outside_root.iterdir()) == []


@pytest.mark.security
@pytest.mark.anyio
async def test_artifact_finalization_is_atomic_and_immutable(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    store = WorkspaceArtifactStore()
    relative_path = PurePosixPath("audio", "artifact.wav")
    artifact_bytes = b"RIFF-controlled-wave"

    async with store.stage(context) as staged:
        staged.path.write_bytes(artifact_bytes)
        stored = await store.finalize(context, staged, relative_path, _origin("artifact"))

    assert stored.path.read_bytes() == artifact_bytes
    assert stored.sha256 == sha256(artifact_bytes).hexdigest()
    # Publication widened who may *read* an artifact, so what remains here is that nobody else may
    # write one. Immutability was never the file mode's job — the conflicting-bytes case below is
    # what enforces it, and it holds for a file the owning process could still overwrite.
    assert stored.path.stat().st_mode & 0o022 == 0

    async with store.stage(context) as staged:
        staged.path.write_bytes(artifact_bytes)
        replay = await store.finalize(context, staged, relative_path, _origin("artifact"))
    assert replay == stored

    with pytest.raises(ArtifactStoreError):
        async with store.stage(context) as staged:
            staged.path.write_bytes(b"RIFF-conflicting-wave")
            await store.finalize(context, staged, relative_path, _origin("artifact"))

    assert stored.path.read_bytes() == artifact_bytes
    staging_root = workspace_root / "artifacts" / ".staging"
    assert not staging_root.exists() or list(staging_root.iterdir()) == []


@pytest.mark.parametrize("operator_umask", [0o022, 0o077])
@pytest.mark.anyio
async def test_a_published_artifact_is_readable_by_a_process_that_does_not_own_it(tmp_path, operator_umask) -> None:
    """A consuming service mounting this workspace reads the bytes, whatever our umask was.

    We recommended volume-mounting the workspace to another team, which only works if a different UID
    can traverse every directory on an artifact's path and open the file. Asserting the mode bits is
    how a single-UID test observes that. The restrictive umask case is the one that produced this
    class of bug for the model cache: a mode passed to `mkdir` or `open` is masked, so the policy has
    to be set on the object rather than requested at creation.

    Staging is deliberately excluded: unpublished bytes stay owner-only.
    """
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    store = WorkspaceArtifactStore()
    relative_path = PurePosixPath("frames", "nested", "frame.jpg")
    previous_umask = os.umask(operator_umask)
    try:
        async with store.stage(context) as staged:
            staged.path.write_bytes(b"\xff\xd8\xff-a-published-frame")
            staging_modes = (
                staged.path.stat().st_mode & 0o777,
                staged.path.parent.stat().st_mode & 0o777,
            )
            stored = await store.finalize(context, staged, relative_path, _origin("frame"))
    finally:
        os.umask(previous_umask)

    artifact_root = workspace_root / "artifacts"
    published_directories = [
        artifact_root,
        artifact_root / "frames",
        artifact_root / "frames" / "nested",
        artifact_root / PROVENANCE_DIRECTORY,
        artifact_root / PROVENANCE_DIRECTORY / "frames",
        artifact_root / PROVENANCE_DIRECTORY / "frames" / "nested",
    ]
    record_path = artifact_root / PROVENANCE_DIRECTORY / f"{relative_path.as_posix()}.json"
    for directory in published_directories:
        assert directory.stat().st_mode & 0o777 == PUBLISHED_DIRECTORY_MODE, directory
    assert stored.path.stat().st_mode & 0o777 == PUBLISHED_FILE_MODE
    assert record_path.stat().st_mode & 0o777 == PUBLISHED_FILE_MODE
    assert all(mode & 0o077 == 0 for mode in staging_modes), staging_modes


def _published_paths(workspace_root, relative_path: PurePosixPath):
    """Every directory and file one publication of `relative_path` owns.

    Both the repair test below and the assertion it makes read the same list, so a level added to
    the layout cannot be repaired without also being asserted.
    """
    artifact_root = workspace_root / "artifacts"
    published = artifact_root
    recorded = artifact_root / PROVENANCE_DIRECTORY
    directories = [published, recorded]
    for part in relative_path.parts[:-1]:
        published = published / part
        recorded = recorded / part
        directories.extend((published, recorded))
    return directories, (
        artifact_root.joinpath(*relative_path.parts),
        artifact_root / PROVENANCE_DIRECTORY / f"{relative_path.as_posix()}.json",
    )


@pytest.mark.parametrize("operator_umask", [0o022, 0o077])
@pytest.mark.anyio
async def test_publication_repairs_an_owner_only_tree_an_earlier_build_wrote(tmp_path, operator_umask) -> None:
    """Republishing repairs the modes of files an earlier build already published.

    An upgraded workspace holds artifacts written when the store published `0400` files inside `0700`
    directories. Walking to a parent repairs the directories on its own, but the file's mode is set on
    the *staged* path before the link, so a replay that finds the name already there never touches it,
    and neither did the provenance record. A consumer mounting the volume can then traverse and list
    the tree and gets `EACCES` on exactly the older artifacts, per artifact rather than per
    deployment, which reads as flakiness rather than as a version boundary.

    The old tree is produced by publishing and then narrowing the result, rather than by hand-building
    one, so the record under test is a real record from the earlier layout.
    """
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    store = WorkspaceArtifactStore()
    relative_path = PurePosixPath("frames", "nested", "frame.jpg")
    artifact_bytes = b"\xff\xd8\xff-a-frame-from-the-previous-build"

    async with store.stage(context) as staged:
        staged.path.write_bytes(artifact_bytes)
        await store.finalize(context, staged, relative_path, _origin("frame"))

    directories, files = _published_paths(workspace_root, relative_path)
    for path in files:
        os.chmod(path, 0o400)
    for directory in directories:
        os.chmod(directory, 0o700)

    previous_umask = os.umask(operator_umask)
    try:
        async with store.stage(context) as staged:
            staged.path.write_bytes(artifact_bytes)
            stored = await store.finalize(context, staged, relative_path, _origin("frame"))
    finally:
        os.umask(previous_umask)

    assert stored.path.read_bytes() == artifact_bytes
    for directory in directories:
        assert directory.stat().st_mode & 0o777 == PUBLISHED_DIRECTORY_MODE, directory
    for path in files:
        assert path.stat().st_mode & 0o777 == PUBLISHED_FILE_MODE, path


@pytest.mark.parametrize("operator_umask", [0o022, 0o077])
@pytest.mark.anyio
async def test_publication_tolerates_an_artifact_root_whose_mode_cannot_be_set(
    tmp_path, operator_umask, monkeypatch
) -> None:
    """A pre-existing artifact root the store may not `chmod` does not fail the publication.

    `chmod` requires ownership. Under rootless Docker an operator works around the container/host UID
    mismatch by creating `artifacts/` themselves at a mode the server can write, and the server then
    owns none of it; some FUSE, virtiofs and CIFS mounts refuse `chmod` outright. Forcing the mode
    unconditionally turns setting it into a precondition of publishing at all, and the resulting
    `PermissionError` reaches a caller as a *retryable* artifact-write failure, which is advice to retry
    a permanently broken condition, before any media work.

    `os.fchmod` is monkeypatched to refuse this one directory rather than mounting a real filesystem:
    ownership and `chmod`-refusing mounts are not reproducible inside a single-UID unit test, and the
    descriptor is matched by inode so only the artifact root is refused and every other level still
    goes through the real call.
    """
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    artifact_root.mkdir(parents=True)
    os.chmod(artifact_root, 0o777)
    unchangeable_inode = artifact_root.stat().st_ino
    real_fchmod = os.fchmod
    refusals = 0

    def refuse_the_artifact_root(descriptor: int, mode: int) -> None:
        nonlocal refusals
        if os.fstat(descriptor).st_ino == unchangeable_inode:
            refusals += 1
            raise PermissionError(1, "Operation not permitted")
        real_fchmod(descriptor, mode)

    monkeypatch.setattr(os, "fchmod", refuse_the_artifact_root)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    store = WorkspaceArtifactStore()
    relative_path = PurePosixPath("frames", "frame.jpg")
    artifact_bytes = b"\xff\xd8\xff-a-frame-in-a-borrowed-root"

    previous_umask = os.umask(operator_umask)
    try:
        async with store.stage(context) as staged:
            staged.path.write_bytes(artifact_bytes)
            stored = await store.finalize(context, staged, relative_path, _origin("frame"))
    finally:
        os.umask(previous_umask)

    assert refusals > 0, "the refusing fchmod was never reached"
    assert stored.path.read_bytes() == artifact_bytes
    # The root keeps the mode the operator gave it, which already grants what a mounting consumer
    # needs; every level the store created itself still takes the policy mode.
    assert artifact_root.stat().st_mode & 0o777 == 0o777
    directories, files = _published_paths(workspace_root, relative_path)
    for directory in directories[1:]:
        assert directory.stat().st_mode & 0o777 == PUBLISHED_DIRECTORY_MODE, directory
    for path in files:
        assert path.stat().st_mode & 0o777 == PUBLISHED_FILE_MODE, path


@pytest.mark.anyio
async def test_publication_refuses_a_root_that_is_neither_readable_nor_correctable(tmp_path, monkeypatch) -> None:
    """The other side of the tolerance: an artifact nobody can read is not published.

    Tolerating a failed `chmod` is only safe while the mode already on disk grants what a mounting
    consumer needs. Where it does not, the publication would produce bytes the consumer we widened
    these modes for cannot open, and retrying will never change that. So it fails non-retryably rather
    than as the retryable write failure a forced `chmod` produced.
    """
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    artifact_root.mkdir(parents=True)
    os.chmod(artifact_root, 0o700)
    unchangeable_inode = artifact_root.stat().st_ino
    real_fchmod = os.fchmod

    def refuse_the_artifact_root(descriptor: int, mode: int) -> None:
        if os.fstat(descriptor).st_ino == unchangeable_inode:
            raise PermissionError(1, "Operation not permitted")
        real_fchmod(descriptor, mode)

    monkeypatch.setattr(os, "fchmod", refuse_the_artifact_root)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    store = WorkspaceArtifactStore()

    with pytest.raises(ArtifactUnreadableError) as failure:
        async with store.stage(context) as staged:
            staged.path.write_bytes(b"\xff\xd8\xff-a-frame-nobody-could-read")
            await store.finalize(
                context,
                staged,
                PurePosixPath("frames", "frame.jpg"),
                _origin("frame"),
            )

    assert isinstance(failure.value, ArtifactStoreError)
    assert failure.value.code == "ARTIFACT_WRITE_FAILED"
    assert failure.value.retryable is False
    assert str(tmp_path) not in str(failure.value)
    assert list(artifact_root.rglob("*.jpg")) == []


@pytest.mark.anyio
async def test_a_store_the_server_may_not_write_is_refused_for_good_and_logged(tmp_path, monkeypatch, caplog) -> None:
    """A store folder this server may not write fails staging once, says what it is, and is logged.

    Docker creates a missing bind-mount source owned by the daemon's user, so on a rootful daemon a
    demo UI that mounted `artifacts/frames` left a root-owned `artifacts/` the server, running as the
    user, could not stage into. That reached callers as the generic, retryable failure: media-curation
    retried every frame window three times, and neither server logged a word.

    `os.mkdir` is refused by monkeypatch, with the `EACCES` a folder another user owns answers: a single-
    uid unit test cannot make one, and a read-only folder of this user's own has its mode corrected by
    the store before it stages.
    """

    def refuse_the_folder(*_args, **_kwargs) -> None:
        raise PermissionError(errno.EACCES, "Permission denied", ".staging")

    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    store = WorkspaceArtifactStore()
    monkeypatch.setattr(os, "mkdir", refuse_the_folder)

    with caplog.at_level(logging.WARNING, logger="media_mcp.artifacts.workspace"):
        with pytest.raises(ArtifactUnwritableError) as failure:
            async with store.stage(context):
                pass

    assert failure.value.code == "ARTIFACT_WRITE_FAILED"
    assert failure.value.retryable is False
    assert f"uid {os.geteuid()}" in str(failure.value)
    assert str(tmp_path) not in str(failure.value)
    assert "staging an artifact failed with EACCES" in caplog.text


@pytest.mark.anyio
async def test_a_publication_the_store_may_not_link_is_refused_for_good(tmp_path, monkeypatch, caplog) -> None:
    """The same refusal when the folder is found but the link into it is not allowed.

    `os.link` is refused by monkeypatch: a folder another user owns cannot be made in a single-uid unit
    test, and a read-only folder of this user's own would have its mode corrected by the store first.
    """

    def refuse_the_link(*_args, **_kwargs) -> None:
        raise PermissionError(errno.EACCES, "Permission denied", "frame.jpg")

    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    store = WorkspaceArtifactStore()
    monkeypatch.setattr(os, "link", refuse_the_link)

    with caplog.at_level(logging.WARNING, logger="media_mcp.artifacts.workspace"):
        with pytest.raises(ArtifactUnwritableError) as failure:
            async with store.stage(context) as staged:
                staged.path.write_bytes(b"\xff\xd8\xff-a-frame-with-nowhere-to-go")
                await store.finalize(context, staged, PurePosixPath("frames", "frame.jpg"), _origin("frame"))

    assert failure.value.retryable is False
    assert "publishing artifacts failed with EACCES on frame.jpg" in caplog.text


@pytest.mark.anyio
async def test_a_full_disk_stays_retryable_but_is_logged(tmp_path, monkeypatch, caplog) -> None:
    """Space can come back, so `ENOSPC` keeps the generic, retryable failure; the log says which it was."""

    def fill_the_disk(*_args, **_kwargs) -> None:
        raise OSError(errno.ENOSPC, "No space left on device", "frame.jpg")

    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    store = WorkspaceArtifactStore()
    monkeypatch.setattr(os, "link", fill_the_disk)

    with caplog.at_level(logging.WARNING, logger="media_mcp.artifacts.workspace"):
        with pytest.raises(ArtifactStoreError) as failure:
            async with store.stage(context) as staged:
                staged.path.write_bytes(b"\xff\xd8\xff-a-frame-on-a-full-disk")
                await store.finalize(context, staged, PurePosixPath("frames", "frame.jpg"), _origin("frame"))

    assert not isinstance(failure.value, ArtifactRefusal)
    assert "publishing artifacts failed with ENOSPC" in caplog.text


@pytest.mark.parametrize(
    ("mode", "policy_mode", "granted"),
    [
        (0o644, PUBLISHED_FILE_MODE, True),
        (0o777, PUBLISHED_DIRECTORY_MODE, True),
        (0o400, PUBLISHED_FILE_MODE, False),
        (0o700, PUBLISHED_DIRECTORY_MODE, False),
        (0o750, PUBLISHED_DIRECTORY_MODE, False),
        (0o600, STAGING_DIRECTORY_MODE, True),
    ],
)
def test_an_existing_mode_is_tolerated_only_when_it_grants_what_the_policy_grants(mode, policy_mode, granted) -> None:
    """One rule decides tolerance for a file, a directory and a record alike.

    It asks only about the group and other bits the policy itself grants, which is read for a file and
    read plus traverse for a directory. A wider mode an operator chose is tolerated, a narrower one is
    not. Staging grants nothing to either, so nothing about it can be too narrow.
    """
    assert grants_consumer_access(mode, policy_mode=policy_mode) is granted


@pytest.mark.anyio
async def test_artifact_batch_finalization_rolls_back_new_files(tmp_path, monkeypatch) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    store = WorkspaceArtifactStore()
    original_link = os.link
    link_calls = 0

    def fail_second_link(*args, **kwargs):
        nonlocal link_calls
        link_calls += 1
        if link_calls == 2:
            raise OSError("injected second-link failure")
        return original_link(*args, **kwargs)

    monkeypatch.setattr(os, "link", fail_second_link)
    async with AsyncExitStack() as stack:
        first = await stack.enter_async_context(store.stage(context))
        second = await stack.enter_async_context(store.stage(context))
        first.path.write_bytes(b"first-jpeg")
        second.path.write_bytes(b"second-jpeg")

        with pytest.raises(ArtifactStoreError):
            await store.finalize_many(
                context,
                (
                    _publication(first, PurePosixPath("frames", "first.jpg")),
                    _publication(second, PurePosixPath("frames", "second.jpg")),
                ),
            )

    assert list((workspace_root / "artifacts").rglob("*.jpg")) == []
    staging_root = workspace_root / "artifacts" / ".staging"
    assert not staging_root.exists() or list(staging_root.iterdir()) == []


@pytest.mark.security
@pytest.mark.anyio
async def test_concurrent_batch_cannot_accept_link_that_another_batch_rolls_back(tmp_path, monkeypatch) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    store = WorkspaceArtifactStore()
    original_link = os.link
    first_linked = Event()
    competing_link_attempted = Event()
    release_first_batch = Event()

    async with AsyncExitStack() as stack:
        first_shared = await stack.enter_async_context(store.stage(context))
        first_later = await stack.enter_async_context(store.stage(context))
        competing_shared = await stack.enter_async_context(store.stage(context))
        first_shared.path.write_bytes(b"shared-jpeg")
        first_later.path.write_bytes(b"later-jpeg")
        competing_shared.path.write_bytes(b"shared-jpeg")

        def coordinate_links(source, destination, **kwargs):
            if source == first_shared.path:
                result = original_link(source, destination, **kwargs)
                first_linked.set()
                release_first_batch.wait()
                return result
            if source == competing_shared.path:
                competing_link_attempted.set()
                return original_link(source, destination, **kwargs)
            if source == first_later.path:
                raise OSError("injected later-link failure")
            return original_link(source, destination, **kwargs)

        monkeypatch.setattr(os, "link", coordinate_links)
        first_failed = Event()
        competing_result = []

        async def finalize_first_batch() -> None:
            with pytest.raises(ArtifactStoreError):
                await store.finalize_many(
                    context,
                    (
                        _publication(first_shared, PurePosixPath("frames", "shared.jpg")),
                        _publication(first_later, PurePosixPath("frames", "later.jpg")),
                    ),
                )
            first_failed.set()

        async def finalize_competing_batch() -> None:
            competing_result.extend(
                await store.finalize_many(
                    context,
                    (_publication(competing_shared, PurePosixPath("frames", "shared.jpg")),),
                )
            )

        async with anyio.create_task_group() as task_group:
            task_group.start_soon(finalize_first_batch)
            # Bounded only as a deadlock breaker. Unbounded, a publication that fails before
            # reaching `os.link` at all hangs this test instead of failing it.
            await to_thread.run_sync(first_linked.wait, 30)
            assert first_linked.is_set(), "the first batch never reached its link"
            task_group.start_soon(finalize_competing_batch)
            await to_thread.run_sync(competing_link_attempted.wait, 0.1)
            release_first_batch.set()

        assert first_failed.is_set()
        assert len(competing_result) == 1
        assert competing_result[0].path.read_bytes() == b"shared-jpeg"
