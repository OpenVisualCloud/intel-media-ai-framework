"""Reading back an artifact this server published earlier.

The first place in this repository where a caller-supplied identifier reaches a filesystem lookup, so
it is a capability of its own with an authorization test rather than a helper inside whichever tool
needed it first. Two properties carry that weight:

- **An artifact this workspace never published and one belonging to another workspace are reported
  identically.** Anything else lets a caller enumerate another workspace's artifact identifiers by
  comparing failures, which is the same collapse `SOURCE_UNAVAILABLE` already makes for sources.
- **The bytes and their provenance are read together, and an artifact missing either is unavailable.**
  Returning bytes whose position on the source timeline is unknown would force the caller's timestamp
  to be taken on trust, and a result citing a frame it cannot locate is the thing this path exists to
  prevent.

The containment, size ceiling, verified snapshot, and cleanup are the source resolver's, reached
through `WorkspaceSourceResolver` configured for the artifact root. This module adds only the
provenance read on top, so there is one descriptor walk in the repository rather than two.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re

from anyio import to_thread

from media_mcp.artifacts.provenance import ArtifactProvenance
from media_mcp.artifacts.workspace import PROVENANCE_DIRECTORY
from media_mcp.contracts.artifact import ArtifactRef
from media_mcp.execution import LocalExecutionContext
from media_mcp.paths import contained_regular_file
from media_mcp.sources.workspace import (
    ARTIFACT_ROOT,
    DEFAULT_MAX_SOURCE_BYTES,
    SourcePolicyError,
    WorkspaceSourceResolver,
    parse_workspace_uri,
)

#: A published artifact's checksum, in the prefixed form a caller copies verbatim out of a result.
#: Deliberately not the bare form a `source` argument takes: the two are different values in different
#: directions, and accepting either here would invite the confusion the prefix exists to prevent.
ARTIFACT_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")

#: An artifact was produced under this server's own ceilings, so the source ceiling bounds it too.
DEFAULT_MAX_ARTIFACT_BYTES = DEFAULT_MAX_SOURCE_BYTES


@dataclass(frozen=True)
class ResolvedArtifact:
    """One verified artifact: an isolated copy of its bytes, and what it is provably about."""

    #: A private read-only snapshot, not the published file. An adapter opens this.
    path: Path
    #: The reference the producing call returned, rebuilt from the record rather than from a request.
    reference: ArtifactRef
    provenance: ArtifactProvenance


class WorkspaceArtifactReader:
    def __init__(
        self,
        *,
        max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
        staging_root: Path | None = None,
    ) -> None:
        self._resolver = WorkspaceSourceResolver(
            max_source_bytes=max_artifact_bytes,
            staging_root=staging_root,
            root=ARTIFACT_ROOT,
        )

    @asynccontextmanager
    async def lease(
        self,
        context: LocalExecutionContext,
        *,
        artifact_uri: str,
        expected_sha256: str,
    ) -> AsyncIterator[ResolvedArtifact]:
        """Verify one published artifact and hold it for the body of the block.

        The order is the property: the URI is parsed, the bytes are snapshotted and checked against
        the caller's digest, and only then is the record read and checked against the same bytes. A
        caller that names the wrong digest never reaches the record, and a record that disagrees with
        the bytes it describes never reaches a model.
        """
        relative_path = self._verified_reference(artifact_uri, expected_sha256)
        async with self._resolver.lease_verified(
            context,
            uri=artifact_uri,
            expected_sha256=expected_sha256.removeprefix("sha256:"),
        ) as resolved:
            provenance = await to_thread.run_sync(
                self._read_record,
                context.workspace_root / ARTIFACT_ROOT.directory,
                relative_path,
                resolved.sha256,
                abandon_on_cancel=False,
            )
            yield ResolvedArtifact(
                path=resolved.path,
                reference=provenance.reference(relative_path),
                provenance=provenance,
            )

    @staticmethod
    def _verified_reference(artifact_uri: str, expected_sha256: str) -> PurePosixPath:
        """Refuse a malformed reference before anything is opened.

        A contract validates both fields at the tool boundary, so reaching here with a malformed
        digest means an unvalidated caller — which is exactly when failing closed matters.
        """
        if not ARTIFACT_DIGEST.match(expected_sha256):
            raise SourcePolicyError(
                "SOURCE_UNAVAILABLE", "The requested source is unavailable."
            )
        return parse_workspace_uri(artifact_uri, ARTIFACT_ROOT)

    @staticmethod
    def _read_record(
        artifact_root: Path, relative_path: PurePosixPath, measured_sha256: str
    ) -> ArtifactProvenance:
        """Load the record beside an artifact, and require it to describe these exact bytes.

        The record is ours, written read-only inside our own root, so the resolved-path containment
        rule `paths.py` owns is the right strength here; the stronger descriptor walk guards the
        untrusted input root.
        """
        record_relative = f"{PROVENANCE_DIRECTORY}/{relative_path.as_posix()}.json"
        try:
            record_path = contained_regular_file(
                artifact_root, record_relative, kind="artifact provenance"
            )
            provenance = ArtifactProvenance.model_validate_json(
                record_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as error:
            # A record that is absent, unreadable, or unparsable is the same answer as an artifact
            # that was never published: this workspace cannot say what these bytes are.
            raise SourcePolicyError(
                "SOURCE_UNAVAILABLE", "The requested source is unavailable."
            ) from error
        if provenance.sha256 != f"sha256:{measured_sha256}":
            raise SourcePolicyError(
                "SOURCE_CHECKSUM_MISMATCH", "The source checksum does not match."
            )
        return provenance
