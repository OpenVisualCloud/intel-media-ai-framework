# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import errno
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from secrets import token_hex
from typing import AsyncContextManager, Protocol

from anyio import CancelScope, Lock, to_thread

from media_mcp.artifacts.provenance import ArtifactOrigin, ArtifactProvenance
from media_mcp.execution import LocalExecutionContext
from media_mcp.paths import (
    PUBLISHED_DIRECTORY_MODE,
    PUBLISHED_FILE_MODE,
    sha256_stream,
)

#: The artifact store's folder in the workspace. The server's startup check reads it too
#: (`configuration.py`), to refuse a store with a folder it cannot write.
ARTIFACT_STORE_DIRECTORY = "artifacts"

#: Where provenance records live, as a dot-prefixed sibling of the published tree in the same way
#: `.staging` is. Keeping them out of the artifact directories means the published tree still holds
#: nothing but artifacts, so a caller reading one cannot stumble into a record instead.
PROVENANCE_DIRECTORY = ".provenance"

#: Staged bytes are not published, so staging keeps an owner-only directory rather than the
#: publication policy `paths.py` owns. That policy widens published artifacts, their directories, and
#: their records to any local user, because a consuming service reads them by mounting this workspace
#: as a different UID; a partial file nothing has linked yet is not something anyone else may read.
#: The published modes are imported from `paths.py` rather than restated here, so this store cannot
#: drift away from the model cache's copy of the same decision.
STAGING_DIRECTORY_MODE = 0o700


logger = logging.getLogger(__name__)


class ArtifactStoreError(RuntimeError):
    pass


class ArtifactRefusal(ArtifactStoreError):
    """A publication the store refuses for a reason no retry changes, named in its own sentence.

    The generic write failure is retryable, and its message is the tool's. A refusal is neither: telling
    a caller to retry spends its budget on the same outcome, and a generic sentence hides which outcome it
    is. `OperationFailure.artifact_write_error` reads both off this type. The sentence names only
    workspace-relative facts, because it reaches callers verbatim.
    """

    code = "ARTIFACT_WRITE_FAILED"
    retryable = False


class ArtifactUnreadableError(ArtifactRefusal):
    """The published bytes exist but no consuming process could open them, and no retry changes that.

    Setting the publication mode is an attempt rather than a precondition, because `chmod` needs
    ownership and both a workspace directory an operator created and a mount that refuses `chmod` at
    all are supported deployments. This is the case where the attempt failed *and* the mode already on
    disk does not grant a mounting consumer read and traverse, so publishing would produce an artifact
    nobody can read. It carries its own retryability because the generic artifact-write failure is
    retryable, and telling a caller to retry a misconfigured volume wastes the retry.
    """


class ArtifactConflictError(ArtifactRefusal):
    """Different bytes are already published under this artifact's name, and no retry changes that.

    Names come from requests rather than content, so this is what a tool that published different bytes
    for the same request meets on its second call. Refusing is right, because a published artifact is
    immutable. The caller needs to hear what happened, though: a generic, retryable write failure sent
    media-curation into three identical retries. The message names the workspace-relative path, never the
    absolute one, because store errors reach callers verbatim.
    """

    def __init__(self, relative_path: PurePosixPath) -> None:
        super().__init__(f"Different bytes are already published as {relative_path}.")


class ArtifactUnwritableError(ArtifactRefusal):
    """The store refuses this server's writes, and no retry changes that.

    A folder of the store that another user owns, typically one the Docker daemon created for a bind
    mount, or a read-only mount. As the generic, retryable write failure it would send media-curation
    into three retries of every frame window and tell the operator nothing. The uid is named because it
    is what the operator has to match; the path is not, because store errors reach callers verbatim. The
    server logs the folder (`_store_failure`).
    """

    def __init__(self) -> None:
        super().__init__(
            f"The workspace's artifact folder is not writable by this server (uid {os.geteuid()}); "
            "the workspace has to belong to the user the server runs as."
        )


#: The errors that mean this server may not write the store at all, which no retry changes, unlike a
#: full disk.
_UNWRITABLE_ERRNOS = frozenset({errno.EACCES, errno.EPERM, errno.EROFS})


def _store_failure(error: OSError, action: str, message: str) -> ArtifactStoreError:
    """The store error for an `OSError`, logged with the cause the caller is not told."""

    logger.warning(
        "artifact store: %s failed with %s on %s",
        action,
        errno.errorcode.get(error.errno or 0, "no errno"),
        error.filename or "an unnamed path",
    )
    if error.errno in _UNWRITABLE_ERRNOS:
        return ArtifactUnwritableError()
    return ArtifactStoreError(message)


def grants_consumer_access(mode: int, *, policy_mode: int) -> bool:
    """Does `mode` already grant another local user everything `policy_mode` would grant it?

    One rule for files, directories and provenance records. It compares only the group and other bits
    the policy itself grants, which is read for a published file, read and traverse for a published
    directory, and nothing at all for staging. A wider mode an operator chose therefore passes, a
    narrower one does not, and the owner bits are none of this rule's business.
    """

    required = policy_mode & 0o077
    return mode & required == required


def _apply_published_mode(descriptor: int, policy_mode: int, *, subject: str) -> None:
    """Try to set `policy_mode` on `descriptor`, and accept a mode that is already good enough.

    The mode goes on the descriptor the `O_NOFOLLOW` walk already holds rather than on a path, so it
    names the object that was opened and not whatever the name resolves to a moment later.

    `chmod` needs ownership, so this is an attempt and never a precondition: an `artifacts/`
    directory an operator created to work around the container/host UID mismatch, and a mount that
    refuses `chmod` at all, both publish correctly as long as what is already there grants a
    mounting consumer read and traverse. Where it does not, the publication would produce bytes
    nobody can read, which is worth failing for. That failure is non-retryable, and it names the mode
    rather than the path, which a caller may not be told.
    """

    try:
        os.fchmod(descriptor, policy_mode)
    except OSError as error:
        existing_mode = os.fstat(descriptor).st_mode & 0o777
        if not grants_consumer_access(existing_mode, policy_mode=policy_mode):
            raise ArtifactUnreadableError(
                f"A published {subject} is at mode {existing_mode:#o}, which a consuming process "
                f"cannot read, and its mode could not be set to {policy_mode:#o}."
            ) from error


def _publish_file_mode(name: str | Path, *, dir_fd: int | None = None) -> None:
    """Apply the published file mode to `name`, opening it to hold a descriptor while doing so."""

    descriptor = os.open(name, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=dir_fd)
    try:
        _apply_published_mode(descriptor, PUBLISHED_FILE_MODE, subject="artifact")
    finally:
        os.close(descriptor)


@dataclass(frozen=True)
class StagedArtifact:
    path: Path


@dataclass(frozen=True)
class StoredArtifact:
    uri: str
    path: Path
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ArtifactPublication:
    """One artifact to publish: its staged bytes, where they go, and where they came from.

    The origin travels with the bytes rather than being recorded afterwards, because a second call
    to record it could fail on its own and leave an artifact nothing knows the source of.
    """

    staged: StagedArtifact
    relative_path: PurePosixPath
    origin: ArtifactOrigin


@dataclass(frozen=True)
class _PreparedArtifact:
    """One publication after the store has hashed it and before any link exists."""

    staged_path: Path
    relative_path: PurePosixPath
    size_bytes: int
    checksum: str
    provenance: ArtifactProvenance


class ArtifactStore(Protocol):
    def stage(self, context: LocalExecutionContext) -> AsyncContextManager[StagedArtifact]: ...

    async def finalize(
        self,
        context: LocalExecutionContext,
        staged: StagedArtifact,
        relative_path: PurePosixPath,
        origin: ArtifactOrigin,
    ) -> StoredArtifact: ...

    async def finalize_many(
        self,
        context: LocalExecutionContext,
        artifacts: tuple[ArtifactPublication, ...],
    ) -> tuple[StoredArtifact, ...]: ...


class WorkspaceArtifactStore:
    def __init__(self) -> None:
        self._transaction_locks: dict[Path, Lock] = {}

    @asynccontextmanager
    async def stage(self, context: LocalExecutionContext) -> AsyncIterator[StagedArtifact]:
        try:
            staged = await to_thread.run_sync(
                self._create_staged_file,
                context.workspace_root / ARTIFACT_STORE_DIRECTORY,
                abandon_on_cancel=False,
            )
        except OSError as error:
            raise _store_failure(error, "staging an artifact", "The artifact could not be staged.") from error
        try:
            yield staged
        finally:
            with CancelScope(shield=True):
                await to_thread.run_sync(
                    self._remove_staged_file,
                    staged.path,
                    abandon_on_cancel=False,
                )

    async def finalize(
        self,
        context: LocalExecutionContext,
        staged: StagedArtifact,
        relative_path: PurePosixPath,
        origin: ArtifactOrigin,
    ) -> StoredArtifact:
        publication = ArtifactPublication(staged=staged, relative_path=relative_path, origin=origin)
        return (await self.finalize_many(context, (publication,)))[0]

    async def finalize_many(
        self,
        context: LocalExecutionContext,
        artifacts: tuple[ArtifactPublication, ...],
    ) -> tuple[StoredArtifact, ...]:
        if not artifacts:
            raise ArtifactStoreError("At least one artifact must be finalized.")
        for publication in artifacts:
            self._validate_relative_path(publication.relative_path)
        if len({publication.relative_path for publication in artifacts}) != len(artifacts):
            raise ArtifactStoreError("Artifact paths must be unique.")
        artifact_root = context.workspace_root / ARTIFACT_STORE_DIRECTORY
        transaction_lock = self._transaction_locks.setdefault(artifact_root, Lock())
        try:
            async with transaction_lock:
                return await to_thread.run_sync(
                    self._finalize_many_sync,
                    artifact_root,
                    artifacts,
                    abandon_on_cancel=False,
                )
        except OSError as error:
            raise _store_failure(error, "publishing artifacts", "The artifacts could not be finalized.") from error
        except ValueError as error:
            raise ArtifactStoreError("The artifacts could not be finalized.") from error

    @staticmethod
    def _create_staged_file(artifact_root: Path) -> StagedArtifact:
        staging_fd = WorkspaceArtifactStore._open_directory(
            artifact_root, (".staging",), directory_mode=STAGING_DIRECTORY_MODE
        )
        try:
            for _ in range(8):
                filename = f"artifact-{token_hex(16)}.partial"
                try:
                    file_descriptor = os.open(
                        filename,
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
                        0o600,
                        dir_fd=staging_fd,
                    )
                except FileExistsError:
                    continue
                os.close(file_descriptor)
                return StagedArtifact(path=artifact_root / ".staging" / filename)
        finally:
            os.close(staging_fd)
        raise OSError("could not allocate artifact staging file")

    @staticmethod
    def _finalize_many_sync(  # pylint: disable=too-many-branches  # one transaction, rolled back as a whole
        artifact_root: Path,
        artifacts: tuple[ArtifactPublication, ...],
    ) -> tuple[StoredArtifact, ...]:
        prepared: list[_PreparedArtifact] = []
        for publication in artifacts:
            if publication.staged.path.parent != artifact_root / ".staging":
                raise ValueError("staged artifact is outside the artifact root")
            # No cancellation in either hashing loop here: finalization is the terminal write the
            # idempotency protocol shields, and a transaction interrupted between links is exactly
            # what that shielding exists to prevent.
            with publication.staged.path.open("rb") as artifact_file:
                checksum, size_bytes = sha256_stream(artifact_file, check_cancelled=False)
                os.fsync(artifact_file.fileno())
            if size_bytes == 0:
                raise ValueError("empty artifact")
            prepared.append(
                _PreparedArtifact(
                    staged_path=publication.staged.path,
                    relative_path=publication.relative_path,
                    size_bytes=size_bytes,
                    checksum=checksum,
                    provenance=ArtifactProvenance.measured(publication.origin, sha256=checksum, size_bytes=size_bytes),
                )
            )

        parent_descriptors: list[int] = []
        created_links: list[tuple[int, str]] = []
        stored_artifacts: list[StoredArtifact] = []
        try:
            for item in prepared:
                parent_fd = WorkspaceArtifactStore._open_directory(artifact_root, item.relative_path.parts[:-1])
                parent_descriptors.append(parent_fd)
                final_name = item.relative_path.parts[-1]
                # Set before the link, so the name never exists at a mode the policy did not choose.
                # Immutability is not what this mode carries: the checksum comparison below is, and
                # it holds for a file the owner can still write.
                _publish_file_mode(item.staged_path)
                try:
                    os.link(
                        item.staged_path,
                        final_name,
                        dst_dir_fd=parent_fd,
                        follow_symlinks=False,
                    )
                    created_links.append((parent_fd, final_name))
                except FileExistsError:
                    existing_fd = os.open(
                        final_name,
                        os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
                        dir_fd=parent_fd,
                    )
                    with os.fdopen(existing_fd, "rb") as existing_file:
                        existing_checksum, _ = sha256_stream(existing_file, check_cancelled=False)
                        if existing_checksum != item.checksum:
                            # A tool that declares its output deterministic never gets here, so this
                            # is a server bug the operator has to see, not only the caller.
                            logger.warning(
                                "Refused different bytes under the published artifact %s.", item.relative_path
                            )
                            raise ArtifactConflictError(item.relative_path) from None
                        # A file an earlier build published carries that build's mode, and the
                        # mode above went on the staged path, which this replay is about to discard.
                        # Repairing it here is what makes the widened policy reach an upgraded
                        # workspace per artifact rather than only per newly created directory.
                        _apply_published_mode(
                            existing_file.fileno(),
                            PUBLISHED_FILE_MODE,
                            subject="artifact",
                        )
                # The record joins the same rollback list as the link above, so the existing
                # unwinding removes both and this loop stays branch-free.
                record_fd = WorkspaceArtifactStore._open_directory(
                    artifact_root,
                    (PROVENANCE_DIRECTORY, *item.relative_path.parts[:-1]),
                )
                parent_descriptors.append(record_fd)
                created_links.extend(
                    WorkspaceArtifactStore._record_provenance(record_fd, f"{final_name}.json", item.provenance)
                )
                final_path = artifact_root.joinpath(*item.relative_path.parts)
                stored_artifacts.append(
                    StoredArtifact(
                        uri=f"workspace://artifacts/{item.relative_path.as_posix()}",
                        path=final_path,
                        size_bytes=item.size_bytes,
                        sha256=item.checksum,
                    )
                )
            for item in prepared:
                item.staged_path.unlink(missing_ok=True)
            for parent_fd in parent_descriptors:
                os.fsync(parent_fd)
        except Exception:
            for parent_fd, final_name in reversed(created_links):
                try:
                    os.unlink(final_name, dir_fd=parent_fd)
                    os.fsync(parent_fd)
                except OSError:
                    pass
            raise
        finally:
            for parent_fd in parent_descriptors:
                os.close(parent_fd)
        return tuple(stored_artifacts)

    @staticmethod
    def _record_provenance(parent_fd: int, name: str, provenance: ArtifactProvenance) -> tuple[tuple[int, str], ...]:
        """Write one provenance record, and report the rollback entry only if it created the file.

        Returning the entry rather than appending to the transaction's list is what keeps the one
        branch here instead of in the finalization loop, which sits at the repository's branch
        ceiling. An idempotent replay finds a record already in place and rewrites nothing: the
        artifact id hashes everything that decided these bytes, so an existing record under the same
        name describes the same artifact, and finding one already there is not a failure.
        """
        payload = provenance.model_dump_json().encode("utf-8")
        try:
            record_fd = os.open(
                name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
                PUBLISHED_FILE_MODE,
                dir_fd=parent_fd,
            )
        except FileExistsError:
            # Rewriting nothing is not the same as leaving the mode alone: a record an earlier build
            # wrote is still at that build's mode, and the rule below cuts both ways. A reader that
            # can open the bytes and not the record has to refuse the artifact just the same.
            _publish_file_mode(name, dir_fd=parent_fd)
            return ()
        try:
            with os.fdopen(record_fd, "wb") as record_file:
                record_file.write(payload)
                record_file.flush()
                # The creation mode above is masked by the operator's umask; this is not. The record
                # carries the same mode as the bytes, because a reader that can open one and not the
                # other cannot say what it has and has to refuse the artifact.
                _apply_published_mode(record_file.fileno(), PUBLISHED_FILE_MODE, subject="record")
                os.fsync(record_file.fileno())
        except Exception:
            # **The file exists from the moment `O_EXCL` succeeded, and a half-written one is worse
            # than none.** Every failure counts, not only an `OSError`: a record whose mode could not
            # be set is unreadable in a different way, and leaving it behind would still make a replay
            # find a record it must not rewrite.
            # The transaction's rollback cannot help: this entry is only added to it on
            # success, deliberately, so that a *replay* which found an existing record never deletes
            # it. So the failing write cleans up after itself, and `O_EXCL` can succeed on a retry.
            # Without this the retry finds a truncated record, rewrites nothing, and publishes an
            # artifact whose provenance cannot be parsed — permanently unreadable.
            with suppress(OSError):
                os.unlink(name, dir_fd=parent_fd)
            raise
        return ((parent_fd, name),)

    @staticmethod
    def _open_directory(
        artifact_root: Path,
        parts: tuple[str, ...],
        *,
        directory_mode: int = PUBLISHED_DIRECTORY_MODE,
    ) -> int:
        """Walk to `parts` under the artifact root, creating each level at the policy mode.

        Setting the mode on every call, rather than only on a level this walk created, is what repairs
        an artifact root created at the old owner-only mode, which would otherwise stay untraversable
        for the consumer that mounted the volume. `_apply_published_mode` owns what happens when the
        store may not set it, and why that is not always a failure.

        The root itself always takes the published mode: `.staging` may be private, but nothing can
        reach a published artifact without traversing the root above it.
        """
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW
        workspace_fd = os.open(artifact_root.parent, flags)
        directory_fd: int | None = None
        try:
            try:
                os.mkdir(
                    artifact_root.name,
                    PUBLISHED_DIRECTORY_MODE,
                    dir_fd=workspace_fd,
                )
            except FileExistsError:
                pass
            directory_fd = os.open(artifact_root.name, flags, dir_fd=workspace_fd)
            _apply_published_mode(directory_fd, PUBLISHED_DIRECTORY_MODE, subject="artifact root")
            for part in parts:
                try:
                    os.mkdir(part, directory_mode, dir_fd=directory_fd)
                except FileExistsError:
                    pass
                next_fd = os.open(part, flags, dir_fd=directory_fd)
                os.close(directory_fd)
                directory_fd = next_fd
                _apply_published_mode(directory_fd, directory_mode, subject="artifact directory")
            return directory_fd
        except Exception:
            if directory_fd is not None:
                os.close(directory_fd)
            raise
        finally:
            os.close(workspace_fd)

    @staticmethod
    def _validate_relative_path(relative_path: PurePosixPath) -> None:
        if (
            relative_path.is_absolute()
            or not relative_path.parts
            or any(part in {"", ".", ".."} for part in relative_path.parts)
        ):
            raise ArtifactStoreError("The artifact path is invalid.")

    @staticmethod
    def _remove_staged_file(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
            path.parent.rmdir()
        except OSError:
            pass
