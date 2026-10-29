from hashlib import sha256
from pathlib import PurePosixPath

import anyio
import pytest

from media_mcp.artifacts.provenance import ArtifactOrigin
from media_mcp.artifacts.read import WorkspaceArtifactReader
from media_mcp.artifacts.workspace import (
    ArtifactPublication,
    PROVENANCE_DIRECTORY,
    WorkspaceArtifactStore,
)
from media_mcp.contracts.artifact import SourceTimeRange
from media_mcp.contracts.common import SourceIdentity
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.sources.workspace import SourcePolicyError


FRAME_BYTES = b"\xff\xd8\xff-a-published-frame"
FRAME_DIGEST = f"sha256:{sha256(FRAME_BYTES).hexdigest()}"
FRAME_URI = "workspace://artifacts/frames/af_frame_0001.jpg"
RELATIVE_PATH = PurePosixPath("frames", "af_frame_0001.jpg")


def _context(workspace_root):
    workspace_root.mkdir(parents=True, exist_ok=True)
    return LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )


async def _publish_frame(store, context):
    origin = ArtifactOrigin(
        artifact_id="af_frame_0001",
        media_type="image/jpeg",
        source_range=SourceTimeRange(start_ns=42_033_333_333, end_ns=42_066_666_666),
        source=SourceIdentity(
            uri="workspace://inputs/basketball.mp4",
            source_id=f"sha256:{'c2' * 32}",
            sha256="c2" * 32,
            size_bytes=48_221_904,
        ),
        tool_contract="sample_frames@0.1.0",
    )
    async with store.stage(context) as staged:
        staged.path.write_bytes(FRAME_BYTES)
        return await store.finalize_many(
            context,
            (
                ArtifactPublication(
                    staged=staged, relative_path=RELATIVE_PATH, origin=origin
                ),
            ),
        )


@pytest.mark.anyio
async def test_a_published_artifact_reads_back_as_a_verified_reference(tmp_path) -> None:
    """The bytes arrive as an isolated snapshot and the reference is rebuilt from the record."""
    context = _context(tmp_path / "workspace")
    store = WorkspaceArtifactStore()
    (stored,) = await _publish_frame(store, context)
    reader = WorkspaceArtifactReader()

    async with reader.lease(
        context, artifact_uri=FRAME_URI, expected_sha256=FRAME_DIGEST
    ) as resolved:
        snapshot_path = resolved.path
        assert snapshot_path != stored.path
        assert snapshot_path.read_bytes() == FRAME_BYTES
        assert resolved.reference.uri == FRAME_URI
        assert resolved.reference.artifact_id == "af_frame_0001"
        assert resolved.reference.media_type == "image/jpeg"
        assert resolved.reference.sha256 == FRAME_DIGEST
        assert resolved.reference.source_range.start_ns == 42_033_333_333
        assert resolved.provenance.source.source_id == f"sha256:{'c2' * 32}"
        assert resolved.provenance.tool_contract == "sample_frames@0.1.0"

    assert not snapshot_path.exists()


@pytest.mark.anyio
async def test_unknown_and_foreign_artifacts_are_indistinguishable(tmp_path) -> None:
    """Otherwise a caller enumerates another workspace's artifact ids by comparing failures.

    The published artifact exists, but it belongs to the first workspace. Asked for through the
    second one, that must be reported exactly as a URI nobody ever published.
    """
    owner = _context(tmp_path / "owner")
    stranger = _context(tmp_path / "stranger")
    store = WorkspaceArtifactStore()
    await _publish_frame(store, owner)
    reader = WorkspaceArtifactReader()

    failures = []
    for uri in (FRAME_URI, "workspace://artifacts/frames/never-published.jpg"):
        with pytest.raises(SourcePolicyError) as error:
            async with reader.lease(
                stranger, artifact_uri=uri, expected_sha256=FRAME_DIGEST
            ):
                pass
        failures.append((error.value.code, str(error.value)))
        assert str(tmp_path) not in str(error.value)

    foreign, unknown = failures
    assert foreign == unknown
    assert foreign[0] == "SOURCE_UNAVAILABLE"


@pytest.mark.anyio
async def test_checksum_mismatch_is_refused_before_the_bytes_are_used(tmp_path) -> None:
    """A record and bytes that disagree is local corruption, and it stops here.

    Both directions are refused: bytes that no longer match what the store measured, and a caller
    naming a digest the artifact never had.
    """
    context = _context(tmp_path / "workspace")
    store = WorkspaceArtifactStore()
    (stored,) = await _publish_frame(store, context)
    reader = WorkspaceArtifactReader()

    with pytest.raises(SourcePolicyError) as error:
        async with reader.lease(
            context, artifact_uri=FRAME_URI, expected_sha256=f"sha256:{'0' * 64}"
        ):
            pass
    assert error.value.code == "SOURCE_CHECKSUM_MISMATCH"

    stored.path.chmod(0o600)
    stored.path.write_bytes(b"\xff\xd8\xff-tampered-after-publication")
    with pytest.raises(SourcePolicyError) as error:
        async with reader.lease(
            context, artifact_uri=FRAME_URI, expected_sha256=FRAME_DIGEST
        ):
            pass
    assert error.value.code == "SOURCE_CHECKSUM_MISMATCH"


@pytest.mark.anyio
async def test_path_policy_matches_the_source_resolver_case_for_case(tmp_path) -> None:
    """One containment rule, applied to a second root rather than reimplemented for it."""
    context = _context(tmp_path / "workspace")
    store = WorkspaceArtifactStore()
    await _publish_frame(store, context)
    artifact_root = context.workspace_root / "artifacts"
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(FRAME_BYTES)
    (artifact_root / "frames" / "linked.jpg").symlink_to(outside)
    reader = WorkspaceArtifactReader()

    rejected = [
        "workspace://artifacts/../outside.jpg",
        "workspace://artifacts/frames/linked.jpg",
        "workspace://artifacts/frames",
        "workspace://inputs/basketball.mp4",
        "workspace://artifacts/frames/af_frame_0001.jpg?range=0-1",
    ]
    for uri in rejected:
        with pytest.raises(SourcePolicyError) as error:
            async with reader.lease(
                context, artifact_uri=uri, expected_sha256=FRAME_DIGEST
            ):
                pass
        assert error.value.code == "SOURCE_UNAVAILABLE", uri
        assert str(tmp_path) not in str(error.value)


@pytest.mark.anyio
async def test_an_artifact_without_a_provenance_record_is_unavailable(tmp_path) -> None:
    """Bytes alone are not a readable artifact.

    An artifact published before provenance existed, or one whose record was removed, cannot say
    which instant it shows. Refusing it is the whole point: the alternative is a result that cites a
    frame it cannot locate.
    """
    context = _context(tmp_path / "workspace")
    store = WorkspaceArtifactStore()
    await _publish_frame(store, context)
    record_path = (
        context.workspace_root
        / "artifacts"
        / PROVENANCE_DIRECTORY
        / "frames"
        / "af_frame_0001.jpg.json"
    )
    record_path.chmod(0o600)
    record_path.unlink()
    reader = WorkspaceArtifactReader()

    with pytest.raises(SourcePolicyError) as error:
        async with reader.lease(
            context, artifact_uri=FRAME_URI, expected_sha256=FRAME_DIGEST
        ):
            pass
    assert error.value.code == "SOURCE_UNAVAILABLE"


@pytest.mark.anyio
async def test_the_read_is_bounded_and_holds_no_descriptor_across_cancellation(
    tmp_path,
) -> None:
    """A cancelled read leaves no snapshot behind, the way a cancelled source lease does not."""
    context = _context(tmp_path / "workspace")
    store = WorkspaceArtifactStore()
    await _publish_frame(store, context)
    reader = WorkspaceArtifactReader()
    leased_path = None

    with anyio.CancelScope() as scope:
        async with reader.lease(
            context, artifact_uri=FRAME_URI, expected_sha256=FRAME_DIGEST
        ) as resolved:
            leased_path = resolved.path
            assert leased_path.exists()
            scope.cancel()
            await anyio.sleep(0)

    assert scope.cancel_called
    assert leased_path is not None
    assert not leased_path.exists()
    assert not leased_path.parent.exists()
