# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""index_chunk takes many moments per call, and its central promise is that one bad moment costs only
that moment. A raised exception anywhere in the loop would discard the whole call - which for an agent
that has just run captioning, detection and ASR over an asset means throwing away the most expensive
work in the system - so every failure mode has to come back as a reported outcome, with a reason code
a caller can branch on, and be counted on the call's indexing record.

The outcomes a bundle can have are exercised here in one call, with the failing one first so that
continuing past it is actually proven rather than implied by ordering.
"""

import pytest
import vectors
from fakes import FakeConnection, fake_acquire, fake_fusion, handler
from media_payloads import (
    SOURCE_ID,
    artifact,
    audio_artifact,
    caption_error_result,
    caption_of,
    caption_result,
    captioned_frame_bundle,
    detect_objects_error_result,
    failed_own_caption,
    frame,
    frame_bundle,
    observation,
    segment_bundle,
    sized_bundle,
    source,
    transcript_segment,
    transcription_execution,
)

from search import search_server
from search.contracts import MAX_BUNDLE_BYTES, REASON_CODES
from search.fuse import BundleRejected, FusionSkipped, transcription_fingerprint
from search.schema_writer import ClassificationMismatch

INDEX_CHUNK = handler(search_server.index_chunk)  # pylint: disable=invalid-name

CONTENT_ID = SOURCE_ID
RECORD_ID = "00000000-0000-0000-0000-000000000001"


class Records:
    """A double for the indexing record: what it was opened with and every outcome counted on it."""

    def __init__(self, fail_create: Exception | None = None, fail_outcome: Exception | None = None) -> None:
        self.created: list[dict] = []
        self.outcomes: list[dict] = []
        self._fail_create = fail_create
        self._fail_outcome = fail_outcome

    async def create(self, conn, **kwargs):
        if self._fail_create is not None:
            raise self._fail_create
        self.created.append(kwargs)
        return RECORD_ID

    async def outcome(self, conn, record_id, outcome):
        assert record_id == RECORD_ID
        if self._fail_outcome is not None:
            raise self._fail_outcome
        self.outcomes.append(outcome)


def _install(monkeypatch, *, fuse=None, ingest=None, embed=None, records=None):
    connection = FakeConnection()
    written: list[dict] = []
    records = records or Records()

    async def fake_embed_batch(texts, profile, is_query=False):
        return [vectors.constant() for _ in texts]

    async def fake_ingest(
        conn, descriptor, tenant, embedding, classification, profile=None, job_id=None, record_id=None, bundle=None
    ):
        written.append(
            {
                "descriptor": descriptor,
                "tenant": tenant,
                "classification": classification,
                "job_id": job_id,
                "record_id": record_id,
                "bundle": bundle,
            }
        )
        return 1

    monkeypatch.setattr(search_server.db, "acquire", fake_acquire(lambda: connection))
    monkeypatch.setattr(search_server.sw, "create_indexing_record", records.create)
    monkeypatch.setattr(search_server.sw, "record_outcome", records.outcome)
    if fuse is not None:
        fake_fusion(monkeypatch, fuse, CONTENT_ID)
    monkeypatch.setattr(search_server, "generate_embeddings_batched", embed or fake_embed_batch)
    monkeypatch.setattr(search_server, "ingest_chunk", ingest or fake_ingest)
    return connection, written, records


def _fake_fuse(bundle):
    case = bundle["case"]
    if case == "no_text":
        raise FusionSkipped(f"no caption/detection/transcript text for chunk {bundle['at']}")
    if case == "malformed":
        raise KeyError("source")
    if case == "unsupported":
        raise BundleRejected("the sample_frames result reports tool contract 'x'", "unsupported_tool_contract")
    return {
        "content_id": CONTENT_ID,
        "chunk_id": bundle["at"],
        "case": case,
        "fused_caption": f"caption for {bundle['at']}",
    }


async def _failing_ingest(
    conn, descriptor, tenant, embedding, classification, profile=None, job_id=None, record_id=None, bundle=None
):
    if descriptor["case"] == "write_error":
        raise RuntimeError("the database refused the connection")
    if descriptor["case"] == "past_duration":
        raise BundleRejected("the moment ends past the asset's duration", "range_past_duration")
    if descriptor["case"] == "mismatch":
        raise ClassificationMismatch(descriptor["content_id"], "restricted", classification)
    return 1


@pytest.fixture
def served(monkeypatch):
    """Fusion and the writer replaced, so a bundle's outcome is decided by its `case` marker."""

    def install(**overrides):
        return _install(monkeypatch, fuse=_fake_fuse, **overrides)

    return install


async def test_one_bad_moment_costs_only_that_moment(served):
    written: list[dict] = []

    async def ingest(conn, descriptor, *args, **kwargs):
        await _failing_ingest(conn, descriptor, *args, **kwargs)
        written.append({"descriptor": descriptor})
        return 1

    served(ingest=ingest)
    bundles = [
        {"case": "write_error", "at": "frame:frm_0"},
        {"case": "no_text", "at": "frame:frm_1"},
        {"case": "malformed", "at": "frame:frm_2"},
        {"case": "ok", "at": "frame:frm_3"},
    ]

    result = await INDEX_CHUNK(bundles=bundles, classification="public")

    assert (result.indexed, result.skipped, result.failed) == (1, 1, 2)
    # One entry per bundle, in the order given, so a caller can line outcomes up with what it sent.
    assert [entry.status for entry in result.results] == ["failed", "skipped", "failed", "indexed"]
    assert [entry.reason_code for entry in result.results] == [
        "write_failed",
        "no_text",
        "malformed_bundle",
        None,
    ]
    assert [entry.chunk_id for entry in result.results] == [
        "frame:frm_0",
        "frame:frm_1",
        "frame:frm_2",
        "frame:frm_3",
    ]
    assert [w["descriptor"]["chunk_id"] for w in written] == ["frame:frm_3"]


@pytest.mark.parametrize(
    ("case", "reason_code"),
    [
        ("write_error", "write_failed"),
        ("past_duration", "range_past_duration"),
        ("mismatch", "classification_mismatch"),
    ],
)
async def test_a_write_failure_is_reported_with_the_moment_it_lost_and_its_code(
    served,
    case,
    reason_code,
):
    """The chunk_id is on this entry because a caller has to know which moment to retry."""
    served(ingest=_failing_ingest)

    result = await INDEX_CHUNK(bundles=[{"case": case, "at": "frame:frm_0"}], classification="public")

    (entry,) = result.results
    assert (entry.status, entry.chunk_id, entry.reason_code) == ("failed", "frame:frm_0", reason_code)
    assert entry.reason


async def test_an_asset_stored_under_another_classification_names_both(served):
    served(ingest=_failing_ingest)

    result = await INDEX_CHUNK(bundles=[{"case": "mismatch", "at": "frame:frm_0"}], classification="public")

    reason = result.results[0].reason or ""
    assert "'restricted'" in reason and "'public'" in reason


async def test_a_bundle_rejected_by_fusion_carries_fusions_code(served):
    served()

    result = await INDEX_CHUNK(bundles=[{"case": "unsupported", "at": "x"}], classification="public")

    (entry,) = result.results
    assert (entry.status, entry.reason_code) == ("failed", "unsupported_tool_contract")
    assert entry.chunk_id == "x"


async def test_the_asset_is_named_once_for_the_call_not_on_every_entry(served):
    served()
    bundles = [
        {"case": "ok", "at": "frame:frm_0"},
        {"case": "no_text", "at": "frame:frm_1"},
        {"case": "ok", "at": "frame:frm_2"},
    ]

    result = await INDEX_CHUNK(bundles=bundles, classification="public")

    assert result.content_ids == [CONTENT_ID]
    assert [entry.status for entry in result.results] == ["indexed", "skipped", "indexed"]
    assert set(result.results[0].model_dump()) == {"status", "chunk_id"}


async def test_each_entry_publishes_only_the_keys_its_own_outcome_has(served):
    """One entry per bundle means these keys are paid for on every moment a caller derived, so each
    outcome carries only what it actually knows."""
    served(ingest=_failing_ingest)
    bundles = [
        {"case": "ok", "at": "frame:frm_0"},
        {"case": "no_text", "at": "frame:frm_1"},
        {"case": "malformed"},
        {"case": "write_error", "at": "frame:frm_3"},
    ]

    result = await INDEX_CHUNK(bundles=bundles, classification="public")
    published = [set(entry.model_dump()) for entry in result.results]

    assert published[0] == {"status", "chunk_id"}, "an indexed moment has nothing to explain"
    assert published[1] == {"status", "chunk_id", "reason_code", "reason"}, "skipped after its key"
    assert published[2] == {"status", "reason_code", "reason"}, "failed before a key was derived"
    assert published[3] == {"status", "chunk_id", "reason_code", "reason"}


async def test_a_failed_write_is_rolled_back_before_the_next_moment(served):
    connection, _, _ = served(ingest=_failing_ingest)

    await INDEX_CHUNK(
        bundles=[{"case": "write_error", "at": "frame:frm_0"}, {"case": "ok", "at": "frame:frm_1"}],
        classification="public",
    )

    assert connection.rollbacks == 1


async def test_a_moment_with_no_text_is_skipped_with_the_reason_why(served):
    served()

    result = await INDEX_CHUNK(bundles=[{"case": "no_text", "at": "frame:frm_0"}], classification="public")

    (entry,) = result.results
    assert (entry.status, entry.reason_code) == ("skipped", "no_text")
    assert entry.reason == "no caption/detection/transcript text for chunk frame:frm_0"
    assert entry.chunk_id == "frame:frm_0"
    assert result.content_ids == []


async def test_a_malformed_bundle_names_the_field_it_was_missing(served):
    served()

    result = await INDEX_CHUNK(bundles=[{"case": "malformed", "at": "frame:frm_0"}], classification="public")

    (entry,) = result.results
    assert (entry.status, entry.reason_code) == ("failed", "malformed_bundle")
    assert entry.reason == "malformed bundle: 'source'"


async def test_every_reason_a_handler_reports_is_in_the_advertised_vocabulary(served):
    served(ingest=_failing_ingest)
    bundles = [
        {"case": case, "at": f"frame:{case}"}
        for case in ("no_text", "malformed", "unsupported", "write_error", "past_duration", "mismatch")
    ]

    result = await INDEX_CHUNK(bundles=bundles, classification="public")

    assert {entry.reason_code for entry in result.results} <= set(REASON_CODES)


async def test_the_tenant_classification_and_job_apply_to_every_moment_in_the_call(served):
    _, written, _ = served()

    await INDEX_CHUNK(
        bundles=[{"case": "ok", "at": "frame:frm_0"}, {"case": "ok", "at": "frame:frm_1"}],
        tenant="acme",
        classification="internal",
        job_id="job-42",
    )

    assert [(w["tenant"], w["classification"], w["job_id"], w["record_id"]) for w in written] == [
        ("acme", "internal", "job-42", RECORD_ID),
        ("acme", "internal", "job-42", RECORD_ID),
    ]


# --- the indexing record --------------------------------------------------------------------------


async def test_the_record_is_opened_once_with_the_outcomes_known_before_any_write(served):
    _, _, records = served()
    bundles = [
        {"case": "no_text", "at": "frame:frm_0"},
        {"case": "malformed"},
        {"case": "ok", "at": "frame:frm_2"},
    ]

    await INDEX_CHUNK(bundles=bundles, tenant="acme", classification="internal", job_id="job-42")

    # A bundle turned away before its key was derived names only its position.
    assert records.created == [
        {
            "tenant": "acme",
            "job_id": "job-42",
            "classification": "internal",
            "bundle_count": 3,
            "outcomes": [
                {
                    "bundle": 0,
                    "content_id": CONTENT_ID,
                    "chunk_id": "frame:frm_0",
                    "status": "skipped",
                    "reason_code": "no_text",
                },
                {
                    "bundle": 1,
                    "content_id": None,
                    "chunk_id": None,
                    "status": "failed",
                    "reason_code": "malformed_bundle",
                },
            ],
        }
    ]


async def test_a_call_without_a_job_still_opens_a_record(served):
    _, _, records = served()

    await INDEX_CHUNK(bundles=[{"case": "ok", "at": "frame:frm_0"}], classification="public")

    assert records.created[0]["job_id"] is None


async def test_every_failed_write_is_counted_on_the_record(served):
    _, _, records = served(ingest=_failing_ingest)

    await INDEX_CHUNK(
        bundles=[
            {"case": "write_error", "at": "frame:frm_0"},
            {"case": "past_duration", "at": "frame:frm_1"},
            {"case": "ok", "at": "frame:frm_2"},
        ],
        classification="public",
    )

    assert records.outcomes == [
        {
            "bundle": 0,
            "content_id": CONTENT_ID,
            "chunk_id": "frame:frm_0",
            "status": "failed",
            "reason_code": "write_failed",
        },
        {
            "bundle": 1,
            "content_id": CONTENT_ID,
            "chunk_id": "frame:frm_1",
            "status": "failed",
            "reason_code": "range_past_duration",
        },
    ]


async def test_each_written_moment_is_counted_under_its_bundle_position(served):
    """The indexed outcome is counted inside the moment's own transaction, so the writer is the one
    told which bundle it is writing."""
    _, written, _ = served()

    await INDEX_CHUNK(
        bundles=[{"case": "no_text", "at": "frame:frm_0"}, {"case": "ok", "at": "frame:frm_1"}],
        classification="public",
    )

    assert [(entry["bundle"], entry["record_id"]) for entry in written] == [(1, RECORD_ID)]


async def test_a_moment_whose_embedding_failed_is_counted_with_its_key(served):
    async def embed(texts, profile, is_query=False):
        return [RuntimeError("gateway timed out") for _ in texts]

    _, _, records = served(embed=embed)

    await INDEX_CHUNK(bundles=[{"case": "ok", "at": "frame:frm_0"}], classification="public")

    assert records.outcomes == [
        {
            "bundle": 0,
            "content_id": CONTENT_ID,
            "chunk_id": "frame:frm_0",
            "status": "failed",
            "reason_code": "embedding_failed",
        }
    ]


async def test_a_record_that_cannot_be_opened_fails_the_call_before_anything_is_written(served):
    """The record is the audit of what a call wrote, so a call that cannot write one writes nothing."""
    embedded: list[list[str]] = []

    async def embed(texts, profile, is_query=False):
        embedded.append(texts)
        return [vectors.constant() for _ in texts]

    _, written, _ = served(embed=embed, records=Records(fail_create=RuntimeError("database down")))

    with pytest.raises(RuntimeError, match="database down"):
        await INDEX_CHUNK(bundles=[{"case": "ok", "at": "frame:frm_0"}], classification="public")

    assert written == []
    assert not embedded


async def test_a_failure_that_cannot_be_counted_still_reaches_the_caller(served):
    """The moment was never written, so the report must still say so even when the record update
    behind it fails."""
    connection, _, _ = served(
        ingest=_failing_ingest,
        records=Records(fail_outcome=RuntimeError("record update failed")),
    )

    result = await INDEX_CHUNK(
        bundles=[{"case": "write_error", "at": "frame:frm_0"}, {"case": "ok", "at": "frame:frm_1"}],
        classification="public",
    )

    assert [entry.status for entry in result.results] == ["failed", "indexed"]
    assert connection.rollbacks == 2


# --- through the real fusion ----------------------------------------------------------------------


@pytest.fixture
def real_fusion(monkeypatch):
    def install(**overrides):
        return _install(monkeypatch, **overrides)

    return install


def _frame(seconds: int) -> dict:
    return captioned_frame_bundle(f"frm_{seconds}s", seconds * 1_000_000_000, f"A scene at {seconds}s")


async def test_a_transcript_segment_bundle_indexes_as_its_own_chunk(real_fusion):
    _, written, _ = real_fusion()
    bundle = segment_bundle(
        transcript_segment(
            "segment-0",
            "there's a fire on the third floor get everyone out",
            "audio_1",
            9_000_000_000,
            11_000_000_000,
        )
    )

    result = await INDEX_CHUNK(bundles=[bundle], classification="public")

    assert result.indexed == 1
    (entry,) = written
    descriptor = entry["descriptor"]
    assert descriptor["chunk_id"].startswith("segment:audio_1:")
    assert descriptor["chunk_id"].endswith(":segment-0")
    assert (descriptor["start_ns"], descriptor["end_ns"]) == (9_000_000_000, 11_000_000_000)
    assert descriptor["language"] == "en"


@pytest.mark.parametrize(
    ("malformed", "reason"),
    [
        ({**_frame(10), "transcript_segment": transcript_segment("s", "x", "a", 0, 1)}, "exactly one of"),
        ({"source": _frame(10)["source"]}, "exactly one of"),
        ({**_frame(10), "transcript": {"segments": []}}, "transcript: Extra inputs are not permitted"),
        ({**_frame(10), "classification": "restricted"}, "classification is set once per call"),
        ({**_frame(10), "frame_caption": {**_frame(10)["frame_caption"], "data": [{"x": 1}]}}, "frame_caption.data"),
        ({**_frame(10), "frame": {**_frame(10)["frame"], "artifact": ["not", "an", "object"]}}, "frame.artifact"),
        ({**_frame(10), "frame": {**_frame(10)["frame"], "frame_id": {"not": "a string"}}}, "frame.frame_id"),
        (
            segment_bundle(transcript_segment("s", "x", "aud_cited", 0, 1), audio=audio_artifact("aud_other")),
            "aud_cited",
        ),
    ],
    ids=[
        "two kinds",
        "no kind",
        "attached transcript",
        "own classification",
        "list caption data",
        "list artifact",
        "object frame id",
        "segment audio mismatch",
    ],
)
async def test_a_malformed_bundle_fails_alone_and_its_sibling_is_written(real_fusion, malformed, reason):
    _, written, _ = real_fusion()

    result = await INDEX_CHUNK(bundles=[malformed, _frame(20)], classification="internal")

    assert [entry.status for entry in result.results] == ["failed", "indexed"]
    assert result.results[0].reason_code == "malformed_bundle"
    assert (result.results[0].reason or "").startswith("malformed bundle: ")
    assert reason in result.results[0].reason
    assert [(w["descriptor"]["chunk_id"], w["classification"]) for w in written] == [
        ("frame:frm_20s", "internal"),
    ]


@pytest.mark.parametrize(
    "failed",
    [
        frame_bundle(
            frame("frm_10s", 10_000_000_000), failed_own_caption(frame("frm_10s", 10_000_000_000)["artifact"])
        ),
        {**_frame(10), "frame_caption": caption_error_result()},
        {**_frame(10), "detect_objects": detect_objects_error_result()},
        {**_frame(10), "detect_objects": detect_objects_error_result("cancelled")},
    ],
    ids=["own caption failed", "caption call failed", "detector failed", "detector cancelled"],
)
async def test_an_upstream_failure_fails_alone_as_retryable_work_not_a_skip(real_fusion, failed):
    _, written, records = real_fusion()

    result = await INDEX_CHUNK(bundles=[failed, _frame(20)], classification="internal")

    assert [entry.status for entry in result.results] == ["failed", "indexed"]
    assert result.results[0].reason_code == "upstream_failed"
    assert "retryable" in (result.results[0].reason or "")
    assert result.results[0].chunk_id == "frame:frm_10s"
    assert records.created[0]["outcomes"] == [
        {
            "bundle": 0,
            "content_id": CONTENT_ID,
            "chunk_id": "frame:frm_10s",
            "status": "failed",
            "reason_code": "upstream_failed",
        }
    ]
    assert [w["descriptor"]["chunk_id"] for w in written] == ["frame:frm_20s"]


_TEN = frame("frm_10s", 10_000_000_000)
_SEGMENT_KEY = f"segment:aud_1:{transcription_fingerprint(transcription_execution())}:s"


def _foreign_caption_bundle() -> dict:
    return frame_bundle(
        _TEN,
        caption_result(
            observation(_TEN["artifact"], "A street.", 0),
            observation(artifact("frm_99s", 99_000_000_000), "Elsewhere.", 1),
        ),
    )


@pytest.mark.parametrize(
    ("bundle_of", "status", "reason_code", "chunk_id"),
    [
        (
            lambda: frame_bundle(_TEN, failed_own_caption(_TEN["artifact"])),
            "failed",
            "upstream_failed",
            "frame:frm_10s",
        ),
        (
            lambda: frame_bundle(_TEN, caption_of(_TEN["artifact"], "x"), tool_contract="sample_frames@9.9.9"),
            "failed",
            "unsupported_tool_contract",
            "frame:frm_10s",
        ),
        (
            lambda: frame_bundle(
                _TEN, caption_of(_TEN["artifact"], "x"), source_block=source(duration_ns=5_000_000_000)
            ),
            "failed",
            "range_past_duration",
            "frame:frm_10s",
        ),
        (_foreign_caption_bundle, "failed", "malformed_bundle", "frame:frm_10s"),
        (lambda: frame_bundle(_TEN), "skipped", "no_text", "frame:frm_10s"),
        (
            lambda: segment_bundle(transcript_segment("s", "bonjour", "aud_1", 0, 1, language="fr")),
            "skipped",
            "language_not_accepted",
            _SEGMENT_KEY,
        ),
    ],
    ids=["upstream failed", "unsupported contract", "past duration", "malformed after key", "no text", "language"],
)
async def test_an_outcome_decided_after_the_key_names_its_moment(
    real_fusion,
    bundle_of,
    status,
    reason_code,
    chunk_id,
):
    """The caller acts on a failed or skipped moment later, and the indexing record lists it, so
    both name the moment once its key is known, whatever the outcome."""
    _, _, records = real_fusion()

    result = await INDEX_CHUNK(bundles=[bundle_of()], classification="internal")

    entry = result.results[0]
    assert (entry.status, entry.reason_code, entry.chunk_id) == (status, reason_code, chunk_id)
    assert records.created[0]["outcomes"] == [
        {
            "bundle": 0,
            "content_id": SOURCE_ID,
            "chunk_id": chunk_id,
            "status": status,
            "reason_code": reason_code,
        }
    ]


@pytest.mark.parametrize(
    "bundle_of",
    [
        lambda: sized_bundle(captioned_frame_bundle("frm_big", 0), MAX_BUNDLE_BYTES + 1),
        lambda: {"not": "a bundle"},
        lambda: {**frame_bundle(_TEN), "frame": {**_TEN, "frame_id": ""}},
    ],
    ids=["too large", "not a bundle", "empty frame id"],
)
async def test_an_outcome_decided_before_the_key_names_no_moment(real_fusion, bundle_of):
    _, _, records = real_fusion()

    result = await INDEX_CHUNK(bundles=[bundle_of()], classification="internal")

    assert result.results[0].chunk_id is None
    (outcome,) = records.created[0]["outcomes"]
    assert (outcome["content_id"], outcome["chunk_id"]) == (None, None)


async def test_an_unsupported_contract_fails_alone_with_its_code(real_fusion):
    real_fusion()
    sampled = frame("frm_10s", 10_000_000_000)
    unsupported = frame_bundle(
        sampled,
        caption_of(sampled["artifact"], "x"),
        tool_contract="sample_frames@9.9.9",
    )

    result = await INDEX_CHUNK(bundles=[unsupported, _frame(20)], classification="public")

    assert [entry.reason_code for entry in result.results] == ["unsupported_tool_contract", None]
    assert "sample_frames@9.9.9" in (result.results[0].reason or "")


async def test_speech_in_a_language_not_accepted_is_skipped_naming_it(real_fusion):
    _, written, _ = real_fusion()
    french = segment_bundle(transcript_segment("s", "bonjour", "aud_1", 0, 1_000, language="fr"))

    result = await INDEX_CHUNK(bundles=[french], classification="public")

    (entry,) = result.results
    assert (entry.status, entry.reason_code) == ("skipped", "language_not_accepted")
    assert "'fr'" in (entry.reason or "")
    assert written == []


@pytest.mark.security
async def test_a_backend_failure_is_reported_without_the_backends_own_text(served):
    """A database or gateway error names hosts, tables and values; the caller gets the reason code and a
    fixed sentence, and the detail stays in the server's log."""

    async def embed(texts, is_query=False):
        return [RuntimeError("gateway http://10.0.0.7:4000 rejected key sk-123") for _ in texts]

    served(ingest=_failing_ingest)
    written = await INDEX_CHUNK(bundles=[{"case": "write_error", "at": "frame:frm_0"}], classification="public")
    served(embed=embed)
    embedded = await INDEX_CHUNK(bundles=[{"case": "ok", "at": "frame:frm_0"}], classification="public")

    assert [(e.reason_code, e.reason) for e in written.results] == [
        ("write_failed", "the moment could not be written; retry")
    ]
    assert [(e.reason_code, e.reason) for e in embedded.results] == [
        ("embedding_failed", "embedding failed; retry this moment")
    ]
