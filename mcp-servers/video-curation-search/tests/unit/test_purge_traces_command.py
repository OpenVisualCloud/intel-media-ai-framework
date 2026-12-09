# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The purge command refuses before it touches the database when no retention period is set."""

import pytest

from search import config, purge_traces


@pytest.mark.security
def test_without_a_retention_period_the_command_exits_without_connecting(monkeypatch, capsys):
    monkeypatch.setattr(config, "SEARCH_TRACE_RETENTION_DAYS", None)

    async def must_not_run(dry_run):
        raise AssertionError("the purge must not connect without a retention period")

    monkeypatch.setattr(purge_traces, "_run", must_not_run)

    assert purge_traces.main([]) == 2
    assert "SEARCH_TRACE_RETENTION_DAYS is not set" in capsys.readouterr().err


@pytest.mark.security
def test_the_command_takes_no_period_of_its_own(monkeypatch):
    monkeypatch.setattr(config, "SEARCH_TRACE_RETENTION_DAYS", None)

    with pytest.raises(SystemExit):
        purge_traces.main(["--older-than", "30"])
