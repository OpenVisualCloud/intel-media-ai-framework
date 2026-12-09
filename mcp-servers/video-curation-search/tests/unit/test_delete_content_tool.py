# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""delete_content's handler: what it passes down, what it reports, and what a failed deletion leaves.

The storage step is replaced or given a fake connection here; what the SQL removes is verified against
real PostgreSQL in tests/integration/test_delete_content.py.
"""

import psycopg
import pytest
from fakes import FakeConnection, fake_acquire, handler

from search import delete, search_server

DELETE_CONTENT = handler(search_server.delete_content)  # pylint: disable=invalid-name  # a module constant: the one handler under test
CONTENT_ID = "c" * 64


@pytest.fixture
def storage(monkeypatch):
    calls: list[dict] = []

    async def fake_delete(conn, **kwargs):
        calls.append(kwargs)
        return {
            "record_id": "rec-1",
            "deleted": {
                "source_asset": 1,
                "artifact": 4,
                "fusion_chunk": 3,
                "text_observation": 5,
                "detection": 2,
                "video_event": 1,
            },
        }

    monkeypatch.setattr(search_server.db, "acquire", fake_acquire(FakeConnection))
    monkeypatch.setattr(search_server, "_delete_content", fake_delete)
    return calls


async def test_the_call_reaches_storage_with_its_asset_kind_and_job(storage):
    await DELETE_CONTENT(
        content_id=CONTENT_ID,
        tenant="acme",
        source_type="transcript_segment",
        job_id="job-7",
    )

    assert storage == [
        {
            "tenant": "acme",
            "source_id": CONTENT_ID,
            "source_type": "transcript_segment",
            "job_id": "job-7",
        }
    ]


async def test_the_counts_are_reported_by_kind_without_storage_names(storage):
    result = await DELETE_CONTENT(content_id=CONTENT_ID, tenant="acme")

    assert result.model_dump() == {
        "record_id": "rec-1",
        "content_id": CONTENT_ID,
        "tenant": "acme",
        "source_type": None,
        "job_id": None,
        "deleted": {
            "assets": 1,
            "artifacts": 4,
            "moments": 3,
            "observations": 5,
            "detections": 2,
            "events": 1,
        },
    }


@pytest.mark.security
async def test_a_database_error_is_raised_after_rolling_back(monkeypatch):
    connection = FakeConnection(fail_on_execute=psycopg.OperationalError("connection lost"))
    monkeypatch.setattr(search_server.db, "acquire", fake_acquire(lambda: connection))

    with pytest.raises(psycopg.OperationalError, match="connection lost"):
        await DELETE_CONTENT(content_id=CONTENT_ID, tenant="acme")

    assert (connection.commits, connection.rollbacks) == (0, 1)


@pytest.mark.security
async def test_an_asset_not_found_is_still_recorded_with_zero_counts(monkeypatch):
    connection = FakeConnection(
        (("?column?",), []),
        (("exists",), [(True,)]),
        (("record_id",), [("rec-2",)]),
    )
    monkeypatch.setattr(search_server.db, "acquire", fake_acquire(lambda: connection))

    result = await DELETE_CONTENT(content_id=CONTENT_ID, tenant="acme")

    assert result.deleted.model_dump() == dict.fromkeys(
        ("assets", "moments", "artifacts", "observations", "detections", "events"),
        0,
    )
    record = connection.params_of(2)
    assert record["exists_in_other_tenant"] is True
    assert connection.commits == 1


def test_every_table_beneath_an_asset_is_counted():
    assert set(delete.DELETED_TABLES) == {
        "source_asset",
        "artifact",
        "fusion_chunk",
        "text_observation",
        "detection",
        "video_event",
    }
