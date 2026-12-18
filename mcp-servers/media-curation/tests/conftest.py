# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest

from curation import config, server
from tests.fakes import FakeMedia


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch):
    monkeypatch.setattr(config, "UPSTREAM_RETRY_BACKOFF_S", 0.0)


@pytest.fixture(autouse=True)
def _media_offers_every_tool(monkeypatch):
    """start_curation and list_curation_plans ask media-processing which tools it offers; no test reaches
    a real one."""
    monkeypatch.setattr(server, "media", FakeMedia())
