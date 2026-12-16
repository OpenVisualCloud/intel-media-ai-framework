# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What is addressable in the served workspace: the inventory half of the source contract.

`workspace.py` resolves and verifies one source a caller named. This names them, with the digest each
call must carry. The two are the same policy read from opposite ends, which is why they are siblings:
a caller cannot participate in a contract whose required field it has no way to obtain, and the digest
is a statement about bytes that only the side holding them can make.

The listing is a directory read and a hash. It opens no pipeline, so it takes no capacity slot and
holds no idempotency key — there is nothing to replay, and nothing to reproduce beyond the digests it
returns. `contracts/workspace.py` records why its result carries no lineage.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial
from pathlib import Path
from secrets import token_urlsafe
from time import monotonic_ns
from urllib.parse import quote

from anyio import to_thread

from media_mcp.contracts.common import ExecutionMetrics
from media_mcp.contracts.workspace import (
    ListWorkspaceInputsResult,
    WorkspaceSource,
    WorkspaceSourcesData,
)
from media_mcp.execution import LocalExecutionContext
from media_mcp.paths import sha256_stream

# The one failure vocabulary every tool renders its errors from. It lives under `pipelines/` because
# every tool that had errors when it was written owned a pipeline; this is the first that does not, so
# the arrow is deliberate rather than a layering slip. A second definition of the same code and message
# here would be the worse answer.
from media_mcp.pipelines.operation import OperationFailure

INPUT_DIRECTORY = "inputs"
# A workspace holds the sources one caller is working on. The bound exists so a directory somebody
# pointed at by mistake produces a truncated listing rather than an unbounded hashing run.
MAX_LISTED_SOURCES = 32


def workspace_sources(
    workspace_root: Path,
    workspace_id: str,
    *,
    check_cancelled: bool,
    limit: int = MAX_LISTED_SOURCES,
) -> WorkspaceSourcesData:
    """Describe every listable file under `workspace_root/inputs`, in a stable order.

    Synchronous and pure apart from reading the files it hashes, so the ordering, the bound, and the
    digests are provable without a server. `check_cancelled` is passed straight to the hashing loop
    and follows the same rule as every other call site: `False` from a synchronous caller, `True` on a
    worker thread launched with `abandon_on_cancel=False`.
    """
    candidates = sorted(_listable_files(workspace_root / INPUT_DIRECTORY), key=lambda path: path.name)
    listed = candidates[:limit]
    return WorkspaceSourcesData(
        workspace_id=workspace_id,
        sources=[_described(path, check_cancelled=check_cancelled) for path in listed],
        truncated=len(candidates) > len(listed),
    )


def _listable_files(input_root: Path) -> Iterator[Path]:
    """Regular files directly under `input_root`, excluding symlinks and dotfiles.

    A symlink is excluded rather than followed: this walks a directory the operator provisioned, and a
    link out of it would put another path's bytes in a reply. Nothing recurses, because the source URI
    form addresses one directory level.
    """
    if not input_root.is_dir():
        return
    for entry in input_root.iterdir():
        if entry.name.startswith(".") or entry.is_symlink() or not entry.is_file():
            continue
        yield entry


def _described(path: Path, *, check_cancelled: bool) -> WorkspaceSource:
    with path.open("rb") as source:
        digest, size_bytes = sha256_stream(source, check_cancelled=check_cancelled)
    return WorkspaceSource(
        uri=f"workspace://{INPUT_DIRECTORY}/{quote(path.name)}",
        expected_sha256=digest,
        size_bytes=size_bytes,
    )


class WorkspaceSourceLister:
    """The service behind `list_workspace_inputs`.

    It takes no request, because there is nothing for a caller to supply: the workspace and the
    identity are the server's, exactly as they are for every media tool, and an argument that could
    name a different directory would be an unauthenticated entry point into the filesystem.
    """

    def __init__(
        self,
        *,
        execution_context: LocalExecutionContext,
        limit: int = MAX_LISTED_SOURCES,
    ) -> None:
        self._execution_context = execution_context
        self._limit = limit

    async def list_sources(self) -> ListWorkspaceInputsResult:
        """Await the listing without blocking the event loop, observing cancellation while hashing.

        `abandon_on_cancel=False` keeps the thread owned, which is what makes `check_cancelled=True`
        legal and stops a cancelled call from reading every file to the end first.
        """
        operation_id = token_urlsafe(18)
        started_ns = monotonic_ns()
        try:
            data = await to_thread.run_sync(
                partial(
                    workspace_sources,
                    self._execution_context.workspace_root,
                    self._execution_context.workspace_handle.workspace_id,
                    check_cancelled=True,
                    limit=self._limit,
                ),
                abandon_on_cancel=False,
            )
        except OSError:
            # A file that cannot be read is reported with the same code as a source that cannot be
            # read, because that is what it is. The path is never echoed: the registry keeps this
            # code deliberately uninformative so a reply cannot be used to enumerate a filesystem.
            return ListWorkspaceInputsResult(  # pyright: ignore[reportCallIssue]  # the defaults of `warnings` and `error` sit in their Annotated Fields, which pyright does not read
                status="error",
                operation_id=operation_id,
                data=None,
                metrics=ExecutionMetrics(elapsed_ns=monotonic_ns() - started_ns),
                error=OperationFailure.source_unavailable().structured_error,
            )
        return ListWorkspaceInputsResult(  # pyright: ignore[reportCallIssue]  # the default of `warnings` sits in its Annotated Field, which pyright does not read
            status="ok",
            operation_id=operation_id,
            data=data,
            metrics=ExecutionMetrics(elapsed_ns=monotonic_ns() - started_ns),
        )
