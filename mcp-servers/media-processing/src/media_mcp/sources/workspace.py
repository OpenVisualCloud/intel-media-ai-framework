# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import logging
import os
import stat
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from shutil import rmtree
from tempfile import gettempdir, mkdtemp
from typing import BinaryIO
from urllib.parse import unquote, urlsplit

from anyio import CancelScope, to_thread

from media_mcp.contracts.source import SourceRef
from media_mcp.execution import LocalExecutionContext
from media_mcp.paths import sha256_stream

logger = logging.getLogger(__name__)

# The source ceiling frozen by the media operating envelope in `docs/using/contract-semantics.md`.
# An integrator wiring this resolver from that profile gets the documented limit instead of a
# `TypeError` or a limit of their own choosing; a caller with a narrower budget still injects one.
DEFAULT_MAX_SOURCE_BYTES = 2 * 1024 * 1024 * 1024


class SourcePolicyError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class ResolvedSource:
    path: Path
    source_id: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class WorkspaceRoot:
    """Which workspace root a resolver serves, and how it reports something absent from it.

    Two roots exist and they differ in exactly one policy. An input a caller names and cannot be
    found is reported as *not found*, because a caller owns the inputs it was given and telling it
    which one is missing costs nothing. A published artifact is reported only as *unavailable*,
    because separating "not yours" from "never existed" would let a caller enumerate another
    workspace's artifact identifiers by comparing failures.

    Everything else — the contained descriptor walk, the size ceiling, the verified snapshot, and its
    removal on every terminal path — is one implementation serving both.
    """

    directory: str
    authority: str
    missing_code: str
    #: What a caller is told when nothing is there. It travels with the code because collapsing two
    #: situations onto one code while still reporting two different messages collapses nothing.
    missing_message: str


#: The served input root. A caller places sources here and addresses them as `workspace://inputs/...`.
INPUT_ROOT = WorkspaceRoot(
    directory="inputs",
    authority="inputs",
    missing_code="SOURCE_NOT_FOUND",
    missing_message="The requested source was not found.",
)
#: The published artifact root, read back as the *input* of a tool whose subject is an earlier tool's
#: output. It is admitted only through an explicitly named artifact channel, never through a
#: tool's `source` argument.
ARTIFACT_ROOT = WorkspaceRoot(
    directory="artifacts",
    authority="artifacts",
    missing_code="SOURCE_UNAVAILABLE",
    missing_message="The requested source is unavailable.",
)


def parse_workspace_uri(uri: str, root: WorkspaceRoot) -> PurePosixPath:
    """The path a `workspace://` URI names inside one root, or a refusal.

    Shared with the artifact reader so a second root cannot grow a second, subtly different parser.

    **The segments are checked as the caller wrote them, before `PurePosixPath` sees them.** pathlib
    collapses `a//b` to `a/b` and reads a leading `//` as an absolute path, so a check on its parts
    cannot see an empty segment, and `workspace://inputs//etc/passwd` once became `/etc/passwd`, which
    `os.open` resolves from `/` whatever `dir_fd` it is given. Every segment must be a plain name: not
    empty, not `.` or `..`, and free of backslashes and control characters (NUL included). The raw
    URI is checked as well as the decoded path, because `urlsplit` silently drops a raw tab, CR or
    LF, so `inputs/a<LF>b` would otherwise name `inputs/ab`.
    """
    if (
        not uri.startswith("workspace://")
        or "?" in uri
        or "#" in uri
        or any(_is_forbidden_character(character) for character in uri)
    ):
        raise _unavailable()
    try:
        parsed = urlsplit(uri)
    except ValueError as error:  # an unbalanced `[` in the authority, for one
        raise _unavailable() from error
    if parsed.scheme != "workspace" or parsed.netloc != root.authority or not parsed.path.startswith("/"):
        raise _unavailable()
    try:
        segments = [unquote(raw_segment, errors="strict") for raw_segment in parsed.path.split("/")[1:]]
    except UnicodeDecodeError as error:
        raise _unavailable() from error
    if not segments or any(
        segment in {"", ".", ".."} or "/" in segment or any(_is_forbidden_character(c) for c in segment)
        for segment in segments
    ):
        raise _unavailable()
    return PurePosixPath(*segments)


def _is_forbidden_character(character: str) -> bool:
    code = ord(character)
    return character == "\\" or code < 0x20 or code == 0x7F or 0xD800 <= code <= 0xDFFF


def _unavailable() -> SourcePolicyError:
    return SourcePolicyError("SOURCE_UNAVAILABLE", "The requested source is unavailable.")


class WorkspaceSourceResolver:
    def __init__(
        self,
        *,
        max_source_bytes: int = DEFAULT_MAX_SOURCE_BYTES,
        staging_root: Path | None = None,
        root: WorkspaceRoot = INPUT_ROOT,
    ) -> None:
        self._max_source_bytes = max_source_bytes
        self._staging_root = staging_root or Path(os.environ.get("MEDIA_MCP_SOURCE_STAGING_ROOT", gettempdir()))
        self._root = root

    @asynccontextmanager
    async def lease(self, context: LocalExecutionContext, source: SourceRef) -> AsyncIterator[ResolvedSource]:
        async with self.lease_verified(context, uri=source.uri, expected_sha256=source.expected_sha256) as resolved:
            yield resolved

    @asynccontextmanager
    async def lease_verified(
        self, context: LocalExecutionContext, *, uri: str, expected_sha256: str
    ) -> AsyncIterator[ResolvedSource]:
        """The same lease, addressed by URI and digest rather than by a tool's `source` argument.

        An artifact reference is not a `SourceRef` and must never be turned into one, so the shared
        machinery is reached here instead of through a shape that would imply it.
        """
        relative_path = parse_workspace_uri(uri, self._root)
        served_root = context.workspace_root / self._root.directory
        resolved = await to_thread.run_sync(
            self._create_snapshot,
            served_root,
            relative_path,
            expected_sha256,
            abandon_on_cancel=False,
        )
        try:
            yield resolved
        finally:
            with CancelScope(shield=True):
                await to_thread.run_sync(
                    self._remove_snapshot,
                    resolved.path.parent,
                    abandon_on_cancel=False,
                )

    def _create_snapshot(
        self,
        input_root: Path,
        relative_path: PurePosixPath,
        expected_sha256: str,
    ) -> ResolvedSource:
        staging_root: Path | None = None
        source_fd: int | None = None
        finalized = False
        try:
            staging_root = Path(mkdtemp(prefix="media-mcp-source-", dir=self._staging_root))
            partial_path = staging_root / "source.partial"
            snapshot_path = staging_root / "source.snapshot"
            try:
                source_fd = self._open_source(input_root, relative_path)
            except FileNotFoundError as error:
                raise SourcePolicyError(self._root.missing_code, self._root.missing_message) from error
            except OSError as error:
                raise SourcePolicyError("SOURCE_UNAVAILABLE", "The requested source is unavailable.") from error

            source_stat = os.fstat(source_fd)
            if not stat.S_ISREG(source_stat.st_mode):
                raise SourcePolicyError("SOURCE_UNAVAILABLE", "The requested source is unavailable.")
            if source_stat.st_size > self._max_source_bytes:
                raise SourcePolicyError(
                    "SOURCE_LIMIT_EXCEEDED",
                    "The requested source exceeds configured limits.",
                )

            source_file = os.fdopen(source_fd, "rb")
            source_fd = None
            with source_file, partial_path.open("xb") as snapshot_file:
                # Cancellation applies: this worker cannot be abandoned, and a source may be
                # gigabytes, so a cancelled request must not wait for the whole copy to finish.
                checksum, size_bytes = sha256_stream(
                    source_file,
                    check_cancelled=True,
                    on_chunk=self._staging_writer(snapshot_file),
                )
                snapshot_file.flush()
                os.fsync(snapshot_file.fileno())

            if checksum != expected_sha256:
                raise SourcePolicyError("SOURCE_CHECKSUM_MISMATCH", "The source checksum does not match.")

            partial_path.chmod(0o400)
            partial_path.replace(snapshot_path)
            finalized = True
            return ResolvedSource(
                path=snapshot_path,
                source_id=f"sha256:{checksum}",
                size_bytes=size_bytes,
                sha256=checksum,
            )
        except OSError as error:
            raise SourcePolicyError("SOURCE_UNAVAILABLE", "The requested source is unavailable.") from error
        finally:
            if source_fd is not None:
                os.close(source_fd)
            if staging_root is not None and not finalized:
                self._remove_snapshot(staging_root)

    def _staging_writer(self, snapshot_file: BinaryIO) -> Callable[[bytes, int], None]:
        """Enforce the size ceiling on the running total, then stage the chunk."""

        def write_chunk(chunk: bytes, size_bytes: int) -> None:
            if size_bytes > self._max_source_bytes:
                raise SourcePolicyError(
                    "SOURCE_LIMIT_EXCEEDED",
                    "The requested source exceeds configured limits.",
                )
            snapshot_file.write(chunk)

        return write_chunk

    @staticmethod
    def _open_source(input_root: Path, relative_path: PurePosixPath) -> int:
        # `dir_fd` confines only a relative name: an absolute one, or one holding a separator, is
        # resolved from somewhere else. The parser already refuses both; this keeps the walk safe on
        # its own if a second caller ever hands it a path the parser did not produce.
        if not relative_path.parts or any(
            part in {"", ".", ".."} or "/" in part or "\x00" in part for part in relative_path.parts
        ):
            raise _unavailable()
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW
        directory_fd = os.open(input_root, directory_flags)
        try:
            for part in relative_path.parts[:-1]:
                next_fd = os.open(part, directory_flags, dir_fd=directory_fd)
                os.close(directory_fd)
                directory_fd = next_fd
            return os.open(
                relative_path.parts[-1],
                os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=directory_fd,
            )
        finally:
            os.close(directory_fd)

    @staticmethod
    def _remove_snapshot(staging_root: Path) -> None:
        for _ in range(2):
            try:
                rmtree(staging_root)
                return
            except FileNotFoundError:
                return
            except OSError:
                pass
        logger.warning("Source snapshot cleanup failed.")
