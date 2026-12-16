# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Execution identity and workspace context for one call, independent of any transport.

Every service, store and resolver needs the verified caller and the workspace its work is confined
to, so this lives at the package root rather than under `mcp/`: the transport composes the layers
below it and none of them may import it back.
"""

from dataclasses import dataclass
from pathlib import Path
from secrets import token_urlsafe

from media_mcp.contracts.workspace import WorkspaceHandle


@dataclass(frozen=True)
class VerifiedIdentity:
    principal_id: str
    tenant_id: str


@dataclass(frozen=True)
class LocalExecutionContext:
    identity: VerifiedIdentity
    workspace_handle: WorkspaceHandle
    workspace_root: Path


class LocalExecutionContextProvider:
    def provision(self, identity: VerifiedIdentity, workspace_root: Path) -> LocalExecutionContext:
        return LocalExecutionContext(
            identity=identity,
            workspace_handle=WorkspaceHandle(workspace_id=token_urlsafe(32)),
            workspace_root=workspace_root.resolve(strict=True),
        )
