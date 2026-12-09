# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Direct tests of ingest.py's persistence functions against a FakeConnection - one level below
search_server.index_chunk's handler tests, which fake ingest_chunk itself and so never exercise the
SQL parameters this module actually builds.
"""

import json

import pytest
import vectors
from fakes import FakeConnection

from search import config, ingest
from search.fuse import BundleRejected
from search.profiles import default_embedding_profile
from search.schema_writer import ClassificationMismatch

CONTENT_ID = "k" * 64

# The asset upsert returns the asset's duration as now stored; none is known here.
_ASSET = (("duration_ns",), [(None,)])
# The statement that clears a moment's earlier derivation returns no rows.
_CLEARED = ((), [()])


def _minimal_descriptor(**overrides) -> dict:
    descriptor = {
        "content_id": CONTENT_ID,
        "chunk_id": "frame:frm_0",
        "start_ns": 0,
        "end_ns": 1_000_000_000,
        "fused_caption": "a caption",
        "descriptor": {},
        "artifact_refs": [],
        "tool_contracts": {},
        "language": None,
        "discontinuity": False,
        "reproducibility": "deterministic",
    }
    descriptor.update(overrides)
    return descriptor


async def test_a_freshly_ingested_chunk_is_stamped_with_the_current_pipeline_version(monkeypatch):
    monkeypatch.setattr(config, "PIPELINE_VERSION", 7)
    connection = FakeConnection(_ASSET, (("chunk_id",), [(1,)]), _CLEARED)

    await ingest.ingest_chunk(
        connection,
        _minimal_descriptor(),
        tenant="default",
        embedding=vectors.constant(),
        profile=default_embedding_profile(),
        classification="public",
    )

    assert connection.params_of(1)["index_version"] == 7


async def test_two_captions_on_one_chunk_keep_their_own_model_lineage():
    """Each observation row records the lineage its own caption record carries, not whichever one
    happens to come first on the chunk."""
    connection = FakeConnection(
        _ASSET,
        (("chunk_id",), [(1,)]),
        _CLEARED,
        (("observation_pk",), [(10,)]),
        (("observation_pk",), [(11,)]),
    )
    descriptor = _minimal_descriptor(
        descriptor={
            "captions": [
                {
                    "kind": "frame",
                    "observation_id": "obs-1",
                    "description": "A man in a red jacket.",
                    "confidence": 0.9,
                    "evidence": None,
                    "lineage": {
                        "model": "vlm-a",
                        "model_revision": "1",
                        "model_profile": "wide",
                        "prompt_profile": "scene",
                    },
                    "tool_contract": "contract-a",
                },
                {
                    "kind": "region",
                    "observation_id": "obs-2",
                    "description": "A red jacket with a zipper.",
                    "confidence": 0.8,
                    "evidence": None,
                    "lineage": {
                        "model": "vlm-b",
                        "model_revision": "2",
                        "model_profile": "crop",
                        "prompt_profile": "region",
                    },
                    "tool_contract": "contract-b",
                },
            ],
        }
    )

    await ingest.ingest_chunk(
        connection,
        descriptor,
        tenant="default",
        embedding=vectors.constant(),
        profile=default_embedding_profile(),
        classification="public",
    )

    frame_params = connection.params_of(3)
    region_params = connection.params_of(4)
    assert frame_params["model"] == "vlm-a" and frame_params["tool_contract"] == "contract-a"
    assert region_params["model"] == "vlm-b" and region_params["tool_contract"] == "contract-b"


async def test_a_caption_observation_is_stamped_with_its_chunks_own_time_span():
    """A caption has no temporal extent of its own distinct from the chunk it describes (a region
    caption's evidence is validated upstream to cite the same instant as its frame), so it should be
    stamped with the chunk's own start_ns/end_ns rather than left with a NULL source_range."""
    connection = FakeConnection(
        _ASSET,
        (("chunk_id",), [(1,)]),
        _CLEARED,
        (("observation_pk",), [(10,)]),
    )
    descriptor = _minimal_descriptor(
        start_ns=5_000_000_000,
        end_ns=6_000_000_000,
        descriptor={
            "captions": [
                {
                    "kind": "frame",
                    "observation_id": "obs-1",
                    "description": "A scene.",
                    "confidence": 0.9,
                    "evidence": None,
                    "lineage": {},
                    "tool_contract": None,
                },
            ],
        },
    )

    await ingest.ingest_chunk(
        connection,
        descriptor,
        tenant="default",
        embedding=vectors.constant(),
        profile=default_embedding_profile(),
        classification="public",
    )

    params = connection.params_of(3)
    assert (params["start_ns"], params["end_ns"]) == (5_000_000_000, 6_000_000_000)


async def test_the_chunks_full_descriptor_is_persisted_not_only_its_cherry_picked_fields():
    """fuse.py builds roughly fifteen provenance fields per chunk (detector ModelLineage, the whole
    transcript object, per-caption lineage); ingest.py only ever cherry-picks specific sub-keys into
    relational columns and the rest is discarded. The nested descriptor dict itself must reach the
    fusion_chunk row so nothing is lost."""
    connection = FakeConnection(_ASSET, (("chunk_id",), [(1,)]), _CLEARED)
    nested = {"frame_id": "frame-1", "detect_objects_meta": {"execution": {"weights_sha256": "abc"}}}
    descriptor = _minimal_descriptor(descriptor=nested)

    await ingest.ingest_chunk(
        connection,
        descriptor,
        tenant="default",
        embedding=vectors.constant(),
        profile=default_embedding_profile(),
        classification="public",
    )

    persisted = json.loads(connection.params_of(1)["descriptor"])
    assert persisted == nested


async def test_a_frame_artifact_is_stamped_with_the_instant_it_covers():
    connection = FakeConnection(_ASSET, _ASSET, (("chunk_id",), [(1,)]), _CLEARED)
    descriptor = _minimal_descriptor(
        artifact_refs=[
            {
                "artifact_id": "art-1",
                "uri": "workspace://frame.jpg",
                "kind": "frame",
                "source_range": {"start_ns": 5_000_000_000, "end_ns": 5_033_000_000},
            },
        ]
    )

    await ingest.ingest_chunk(
        connection,
        descriptor,
        tenant="default",
        embedding=vectors.constant(),
        profile=default_embedding_profile(),
        classification="public",
    )

    assert connection.params_of(1)["source_pts_ns"] == 5_000_000_000


async def test_a_moments_earlier_derivation_is_cleared_before_its_new_rows_are_written():
    """Replaying a moment replaces it: the rows beneath the upserted moment are deleted inside the
    same transaction, after the moment's own key is known and before anything new is inserted."""
    connection = FakeConnection(
        _ASSET,
        (("chunk_id",), [(42,)]),
        _CLEARED,
        (("observation_pk",), [(10,)]),
        ((), [()]),
    )
    descriptor = _minimal_descriptor(
        descriptor={
            "captions": [
                {
                    "kind": "frame",
                    "observation_id": "obs_0001",
                    "description": "A scene.",
                    "confidence": None,
                    "evidence": None,
                    "lineage": {},
                    "tool_contract": None,
                },
            ],
            "detections": [{"detection_id": "det_0001", "label": "person", "confidence": 0.9}],
        }
    )

    await ingest.ingest_chunk(
        connection,
        descriptor,
        tenant="default",
        embedding=vectors.constant(),
        profile=default_embedding_profile(),
        classification="public",
    )

    statements = [sql for sql, _ in connection.executed]
    assert "INSERT INTO fusion_chunk" in statements[1]
    assert "DELETE FROM text_observation" in statements[2]
    assert "DELETE FROM detection" in statements[2]
    assert "DELETE FROM video_event" in statements[2]
    assert connection.params_of(2) == {"chunk_id": 42}
    assert "INSERT INTO text_observation" in statements[3]
    assert "INSERT INTO detection" in statements[4]
    assert connection.commits == 1


async def test_a_region_caption_stores_the_region_it_describes():
    """caption_image echoes the region an observation describes; that box, not the observation's
    evidence, is what the row's region column records."""
    connection = FakeConnection(
        _ASSET,
        (("chunk_id",), [(1,)]),
        _CLEARED,
        (("observation_pk",), [(10,)]),
    )
    box = {"x_min": 0.1, "y_min": 0.2, "x_max": 0.4, "y_max": 0.6}
    descriptor = _minimal_descriptor(
        descriptor={
            "captions": [
                {
                    "kind": "region",
                    "observation_id": "obs_0001",
                    "description": "A red jacket.",
                    "confidence": None,
                    "region": box,
                    "evidence": {"artifact_id": "frm_0", "source_pts_ns": 0},
                    "lineage": {},
                    "tool_contract": None,
                },
            ],
        }
    )

    await ingest.ingest_chunk(
        connection,
        descriptor,
        tenant="default",
        embedding=vectors.constant(),
        profile=default_embedding_profile(),
        classification="public",
    )

    params = connection.params_of(3)
    assert params["modality"] == "entity_caption"
    assert json.loads(params["region"]) == box
    assert params["artifact_id"] == "frm_0"


@pytest.mark.security
async def test_the_asset_and_its_moment_are_written_with_the_calls_classification():
    connection = FakeConnection(_ASSET, (("chunk_id",), [(1,)]), _CLEARED)

    await ingest.ingest_chunk(
        connection,
        _minimal_descriptor(),
        tenant="default",
        embedding=vectors.constant(),
        profile=default_embedding_profile(),
        classification="confidential",
    )

    assert connection.params_of(0)["classification"] == "confidential"
    assert connection.params_of(1)["classification"] == "confidential"


@pytest.mark.security
async def test_an_asset_stored_under_another_classification_stops_the_write_before_the_moment():
    """The upsert matches no row when the stored classification differs; the writer then reads the
    stored one to name it, and raises before any artifact or moment is written."""
    connection = FakeConnection(((), []), (("classification",), [("restricted",)]))

    with pytest.raises(ClassificationMismatch, match="'restricted'.*'public'"):
        await ingest.ingest_chunk(
            connection,
            _minimal_descriptor(),
            tenant="default",
            embedding=vectors.constant(),
            profile=default_embedding_profile(),
            classification="public",
        )

    assert len(connection.executed) == 2


async def test_the_moment_records_its_contracts_language_discontinuity_and_job():
    connection = FakeConnection(_ASSET, (("chunk_id",), [(1,)]), _CLEARED)
    descriptor = _minimal_descriptor(
        tool_contracts={"transcribe_audio": "transcribe_audio@0.1.0"},
        language="en-US",
        discontinuity=True,
    )

    await ingest.ingest_chunk(
        connection,
        descriptor,
        tenant="default",
        embedding=vectors.constant(),
        profile=default_embedding_profile(),
        classification="public",
        job_id="job-42",
    )

    params = connection.params_of(1)
    assert json.loads(params["tool_contracts"]) == {"transcribe_audio": "transcribe_audio@0.1.0"}
    assert (params["language"], params["discontinuity"], params["job_id"]) == ("en-US", True, "job-42")


async def test_the_moment_records_the_embedding_configuration_that_built_its_vector(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_MODEL_REVISION", "rev-7")
    connection = FakeConnection(_ASSET, (("chunk_id",), [(1,)]), _CLEARED)

    await ingest.ingest_chunk(
        connection,
        _minimal_descriptor(),
        tenant="default",
        embedding=vectors.constant(),
        profile=default_embedding_profile(),
        classification="public",
    )

    params = connection.params_of(1)
    assert params["embed_model"] == config.EMBEDDING_MODEL
    assert params["embed_model_revision"] == "rev-7"
    assert params["embed_dim"] == config.EMBEDDING_DIM
    assert params["embed_query_prefix"] == config.embedding_query_prefix()
    assert params["embed_document_prefix"] == config.EMBEDDING_DOCUMENT_PREFIX
    assert params["embed_max_input_words"] > 0
    assert params["vector_namespace"] == f"{config.EMBEDDING_MODEL}@rev-7@{config.EMBEDDING_DIM}"


async def test_an_unpinned_revision_is_recorded_as_none_and_named_in_the_namespace(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_MODEL_REVISION", "")
    connection = FakeConnection(_ASSET, (("chunk_id",), [(1,)]), _CLEARED)

    await ingest.ingest_chunk(
        connection,
        _minimal_descriptor(),
        tenant="default",
        embedding=vectors.constant(),
        profile=default_embedding_profile(),
        classification="public",
    )

    params = connection.params_of(1)
    assert params["embed_model_revision"] is None
    assert params["vector_namespace"] == f"{config.EMBEDDING_MODEL}@unpinned@{config.EMBEDDING_DIM}"


async def test_a_moment_past_the_stored_duration_stops_before_anything_beneath_the_asset():
    """A duration an earlier call recorded applies to a bundle that carries none."""
    duration_ns = 500_000_000
    connection = FakeConnection((("duration_ns",), [(duration_ns,)]))

    with pytest.raises(BundleRejected) as raised:
        await ingest.ingest_chunk(
            connection,
            _minimal_descriptor(end_ns=duration_ns + config.DURATION_TOLERANCE_NS + 1),
            tenant="default",
            embedding=vectors.constant(),
            profile=default_embedding_profile(),
            classification="public",
        )

    assert raised.value.reason_code == "range_past_duration"
    assert len(connection.executed) == 1
    assert connection.commits == 0


async def test_a_moment_within_the_tolerance_past_the_stored_duration_is_written():
    duration_ns = 500_000_000
    connection = FakeConnection(
        (("duration_ns",), [(duration_ns,)]),
        (("chunk_id",), [(1,)]),
        _CLEARED,
    )

    await ingest.ingest_chunk(
        connection,
        _minimal_descriptor(end_ns=duration_ns + config.DURATION_TOLERANCE_NS),
        tenant="default",
        embedding=vectors.constant(),
        profile=default_embedding_profile(),
        classification="public",
    )

    assert connection.params_of(1)["end_ns"] == duration_ns + config.DURATION_TOLERANCE_NS


async def test_the_moment_is_counted_on_the_record_in_its_own_transaction():
    connection = FakeConnection(_ASSET, (("chunk_id",), [(1,)]), _CLEARED, ((), [()]))

    await ingest.ingest_chunk(
        connection,
        _minimal_descriptor(),
        tenant="default",
        embedding=vectors.constant(),
        profile=default_embedding_profile(),
        classification="public",
        record_id="record-1",
        bundle=4,
    )

    sql, params = connection.executed[-1]
    assert "UPDATE indexing_record" in sql
    assert params is not None
    assert (params["record_id"], params["status"], params["reason_code"]) == ("record-1", "indexed", None)
    descriptor = _minimal_descriptor()
    assert json.loads(params["outcome"]) == [
        {
            "bundle": 4,
            "content_id": descriptor["content_id"],
            "chunk_id": descriptor["chunk_id"],
            "status": "indexed",
            "reason_code": None,
        }
    ]
    assert connection.commits == 1
