# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Search, end to end, one query at a time: the 12 probes (top 5 against gold) and their latency."""

from __future__ import annotations

import time

import httpx
import pytest

from maif_bench import assert_valid, measure, media
from maif_bench.clients import call_ok, load_probes, probe_record, searchable
from maif_bench.records import Role
from maif_bench.results import Run


def test_search(run: Run, clip: media.Clip) -> None:
    run.require("deterministic")
    vcs = run.mcp("video-curation-search", 120.0)
    if not searchable(vcs, run.saved.get("curate.sha256") or clip.sha256):  # the id curate indexed
        pytest.skip("the bench clip is not indexed: run scenarios/bench/test_80_curate.py first")
    call_ok(vcs, "search", {"query": "a frame of a film", "top_n": 10})  # warm-up
    probes = load_probes()
    engines: dict[str, Role] = {"embed": "product", "rerank": "product"}
    with measure("search", run, case="search", units=len(probes), unit="query", engines=engines) as m:
        m.data["index_job"] = run.saved.get("curate.job")  # None: the index is from another run
        m.data["probes"], m.data["requests"] = [], []
        for probe, query in probes:
            sent, error, result = time.monotonic(), None, None
            try:
                result = call_ok(vcs, "search", {"query": query, "top_n": 10})
            except (AssertionError, RuntimeError, httpx.HTTPError) as failure:  # a failed query is a record
                error = f"{type(failure).__name__}: {failure}"[:200]
            done = time.monotonic()
            m.busy(sent, done)
            m.data["requests"].append({"role": "search", "sent_s": sent, "last_byte_s": done, "ok": error is None})
            m.data["probes"].append(probe_record(probe, result, error))
            m.deliver(1 if error is None else 0)
    assert_valid(m.record)
