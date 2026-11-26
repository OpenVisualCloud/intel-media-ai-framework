"""Curate a video in this run's tenant, then search it, read its evidence, and delete it."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from maif_tests.expect import check_keywords, evidence_within, ok
from maif_tests.media import MediaFixture
from maif_tests.wait import poll_curation_job

# If the two-frame clip does not curate into searchable moments, switch to h264-bframes-4s.mp4.
VIDEO = "h264-drawn-digits-2f.mp4"
PLAN = "frames-captioned"
CLASSIFICATION = "internal"
QUERY = "digits numbers text HOME AWAY"
CAPTION_KEYWORDS = [["digit", "digits", "number", "numbers", "text", "home", "away", "white", "black", "glyph"]]

pytestmark = [pytest.mark.curation, pytest.mark.slow]


@dataclass(frozen=True)
class Curated:
    fixture: MediaFixture
    job_id: str


def _searchable(mcp, content_id: str, tenant: str) -> bool:
    state = ok(mcp.search.call("get_index_state", {"content_id": content_id, "tenant": tenant}))
    assets = [a for a in state.get("assets") or [] if a.get("content_id") == content_id]
    return bool(assets) and int(assets[0].get("searchable") or 0) > 0


@pytest.fixture(scope="module", name="curated")
def curated_fixture(workspace, mcp, media, tenant, module_cleanup):
    """Curate VIDEO once for this module; on teardown delete it and check it is no longer searchable."""
    fixture = media(VIDEO)
    content_id = fixture.content_id
    staged = workspace.stage(fixture, module_cleanup)
    args = {
        "source_uri": staged.uri,
        "source_sha256": staged.sha256,
        "classification": CLASSIFICATION,
        "plan": PLAN,
        "tenant": tenant,
    }
    first = ok(mcp.curation.call("start_curation", args))
    job_id = str(first["job_id"])
    module_cleanup.add(
        f"delete_content {content_id}",
        lambda: ok(mcp.search.call("delete_content", {"content_id": content_id, "tenant": tenant})),
    )
    module_cleanup.add(
        f"cancel_curation_job {job_id}", lambda: ok(mcp.curation.call("cancel_curation_job", {"job_id": job_id}))
    )

    second = ok(mcp.curation.call("start_curation", args))
    assert (second["job_id"], second["deduplicated"]) == (job_id, True), f"repeat start_curation: {second}"

    job = poll_curation_job(mcp.curation, job_id)
    assert job["status"] == "succeeded", f"curation job {job_id} ended {job['status']!r}: {job}"

    yield Curated(fixture, job_id)

    ok(mcp.search.call("delete_content", {"content_id": content_id, "tenant": tenant}))
    assert not _searchable(mcp, content_id, tenant), f"{content_id} is still searchable after delete_content"


def _evidence(mcp, curated: Curated, tenant: str) -> list[dict]:
    duration_ns = int(curated.fixture.manifest["duration_ns"])
    return ok(
        mcp.search.call(
            "retrieve_evidence",
            {
                "content_id": curated.fixture.content_id,
                "from_ns": 0,
                "to_ns": duration_ns + 1_000_000_000,
                "limit": 50,
                "offset": 0,
                "tenant": tenant,
            },
        )
    )


def test_curated_video_is_searchable(curated, mcp, tenant) -> None:
    content_id = curated.fixture.content_id
    assert _searchable(mcp, content_id, tenant), f"{content_id} is not searchable after job {curated.job_id}"
    found = ok(mcp.search.call("search", {"query": QUERY, "tenant": tenant, "top_n": 10}))
    assert any(c.get("content_id") == content_id for c in found.get("chunks") or []), f"not found: {found}"


def test_evidence_lies_within_the_video(curated, mcp, tenant) -> None:
    rows = _evidence(mcp, curated, tenant)
    evidence_within(rows, int(curated.fixture.manifest["duration_ns"]), tolerance_ns=500_000_000)


def test_classification_filter_hides_internal_content(curated, mcp, tenant) -> None:
    args = {"query": QUERY, "tenant": tenant, "allowed_classifications": ["public"], "top_n": 10}
    found = ok(mcp.search.call("search", args))
    leaked = [c for c in found.get("chunks") or [] if c.get("content_id") == curated.fixture.content_id]
    assert not leaked, f"{CLASSIFICATION} content returned under a public-only filter: {leaked}"


@pytest.mark.quality
def test_captions_describe_the_video(curated, mcp, tenant) -> None:
    captions = " ".join(str(row.get("fused_text") or "") for row in _evidence(mcp, curated, tenant))
    assert check_keywords(captions, CAPTION_KEYWORDS), f"captions miss {CAPTION_KEYWORDS}: {captions!r}"
