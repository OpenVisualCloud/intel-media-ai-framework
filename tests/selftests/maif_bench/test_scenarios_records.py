# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The curate, search and ask scenarios' records on the fakes: which clip id they look for, and what they save."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

SCENARIOS = Path(__file__).resolve().parents[2] / "scenarios" / "bench"
CASES = ("bench/test_80_curate.py", "bench/test_85_search.py", "bench/test_90_ask.py")
FEATURES = {"call-log": True, "florence-metrics": True, "deterministic": True}
OTHER = "ab" * 32  # a fresh cut's own sha256: decoded-equal to the pinned clip, byte-different
CONFTEST = f"""
import json, os
from dataclasses import replace
from pathlib import Path
import fakes
import maif_bench.clients as clients
import maif_bench.media as media
fakes.install(Path(os.environ["BENCH_FAKE_DIR"]), json.loads(os.environ["BENCH_FAKE"]))
if os.environ.get("BENCH_OTHER_CUT"):
    cut = replace(media.clip(), sha256="{OTHER}")
    media.clip = lambda *_, **__: cut
    clients.searchable = lambda vcs, sha256: sha256 == "{OTHER}"  # only the id curate indexed is searchable
pytest_plugins = ["maif_tests.plugin"]
"""


def _run(
    pytester: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *args: str,
    other_cut: bool = False,
    tail: str = "",
    files: dict[str, str] | None = None,
    **options: Any,
) -> tuple[pytest.RunResult, list[dict[str, Any]]]:
    shutil.copytree(SCENARIOS, pytester.path / "bench", ignore=shutil.ignore_patterns("__pycache__"))
    pytester.makeconftest(CONFTEST + tail)
    for name, source in (files or {}).items():
        (pytester.path / "bench" / name).write_text(source, encoding="utf-8")
    monkeypatch.setenv("BENCH_FAKE_DIR", str(tmp_path))
    monkeypatch.setenv("BENCH_FAKE", json.dumps({"features": FEATURES, **options}))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))
    monkeypatch.setenv("BENCH_OTHER_CUT", "1" if other_cut else "")
    result = pytester.runpytest_subprocess(*args, "-p", "no:cacheprovider")
    lines = (tmp_path / "run" / "records.jsonl").read_text(encoding="utf-8").splitlines()
    return result, [json.loads(x) for x in lines]


def test_search_and_ask_look_for_the_id_curate_indexed(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch,
                                                       tmp_path: Path) -> None:  # fmt: skip
    result, _ = _run(pytester, monkeypatch, tmp_path, *CASES, other_cut=True)
    result.assert_outcomes(passed=6)  # not skipped as "the bench clip is not indexed"


def test_search_without_curate_looks_for_the_clip_fixtures_id(pytester: pytest.Pytester,
                                                              monkeypatch: pytest.MonkeyPatch,
                                                              tmp_path: Path) -> None:  # fmt: skip
    result, _ = _run(pytester, monkeypatch, tmp_path, CASES[1], other_cut=True)
    result.assert_outcomes(passed=1)  # the cut's own sha256, not the pin's


FAILED_JOB = """
import maif_tests.wait as wait
wait.poll_curation_job = lambda *_, **__: {"job_id": "cur_a", "status": "failed", "tenant": "local", "content_id": "x",
    "counts": {}, "error_count": 1, "error_kinds": {}, "created_at": 1.0, "started_at": 1.0, "finished_at": 2.0}
"""


def test_a_failed_curate_is_not_the_index_job_of_search(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch,
                                                        tmp_path: Path) -> None:  # fmt: skip
    _, records = _run(pytester, monkeypatch, tmp_path, CASES[0], CASES[1], tail=FAILED_JOB)
    blocks = {x["name"]: x for x in records if x["kind"] == "block"}
    assert blocks["curate"]["data"]["validity"]["status"] == "failed"
    assert blocks["search"]["data"]["index_job"] is None  # the run did not build the index


def test_the_wer_reference_is_saved_without_curate(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch,
                                                   tmp_path: Path) -> None:  # fmt: skip
    check = "def test_it(run, reference):\n    assert run.saved['curate.subtitles']\n"
    result, records = _run(pytester, monkeypatch, tmp_path, "bench/test_ref.py", files={"test_ref.py": check})
    result.assert_outcomes(passed=1)
    assert any(x["kind"] == "data" and x["name"] == "curate.subtitles" for x in records)
