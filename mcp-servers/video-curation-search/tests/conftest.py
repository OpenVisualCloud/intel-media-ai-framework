# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest

from search import ingest, profiles


@pytest.fixture(scope="session")
def anyio_backend():
    return "asyncio"


@pytest.fixture
def deployment_default_profile(request, monkeypatch):
    """Answer every tenant's embedding profile read with the deployment default, without SQL.

    Handler tests replay canned results for the handler's own queries in order; the profile read is
    the same in every handler and is exercised by tests/unit/test_profiles.py and, against real
    Postgres, tests/integration/test_model_selection.py. The default is built per call, so a test
    that changes the default model's settings sees them. A test marked real_profile_reads keeps the
    real reads.
    """
    if request.node.get_closest_marker("real_profile_reads") is not None:
        return

    async def tenant_embedding_profile(conn, tenant):
        return profiles.default_embedding_profile()

    async def hold_embedding_profile(conn, tenant):
        return profiles.default_embedding_profile().namespace

    monkeypatch.setattr(profiles, "tenant_embedding_profile", tenant_embedding_profile)
    monkeypatch.setattr(ingest, "hold_embedding_profile", hold_embedding_profile)
