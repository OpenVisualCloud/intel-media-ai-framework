# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""fuzzrun: harness discovery, import paths, libFuzzer's output, findings, the command line, the host lock and the
run report. Standard library and pytest only; ./check.sh --test runs it."""

from __future__ import annotations

import fcntl
import os
import sys
from pathlib import Path

import pytest

import fuzzrun
from fuzzrun import Finding, Harness, Outcome

SERVERS = ("media-processing", "media-curation", "video-curation-search")


def test_every_server_has_harnesses_with_seeds_and_a_trigger() -> None:
    for server in SERVERS:
        directory = fuzzrun.ROOT / "mcp-servers" / server / "tests" / "fuzz"
        assert (directory / "test_fuzz.py").is_file(), server
        found = fuzzrun.harnesses(directory)
        assert found, server
        for harness in found:
            assert harness.server.name == server and harness.id == f"{server}/{harness.target}"
            assert any(harness.seeds.iterdir()), f"{harness.id} has no seeds in {harness.seeds}"


def test_known_findings_must_name_an_existing_harness(tmp_path: Path) -> None:
    (tmp_path / "fuzz_real.py").write_text("", encoding="utf-8")
    assert [h.target for h in fuzzrun.harnesses(tmp_path, {"real": {"sig": "why"}})] == ["real"]
    with pytest.raises(ValueError, match="gone"):
        fuzzrun.harnesses(tmp_path, {"gone": {"sig": "why"}})


def test_import_roots_are_fuzzlib_then_the_servers_own_pytest_path_then_its_src_and_tests() -> None:
    roots = [
        r.relative_to(fuzzrun.ROOT).as_posix()
        for r in fuzzrun.import_roots(fuzzrun.ROOT / "mcp-servers/media-curation")
    ]
    assert roots == [
        "mcp-servers/fuzzing",
        "mcp-servers/media-curation/src",
        "mcp-servers/media-processing/src",
        "mcp-servers/video-curation-search/src",
        "mcp-servers/media-curation/tests",
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "#5\tINITED cov: 1\n#7184491\tDONE   cov: 954 ft: 1512 corp: 133/10326b lim: 4096 exec/s: 1\n",
            (7184491, 954, 133),
        ),
        ("#17\tINITED exec/s: 0 rss: 66Mb\n#17\tDONE   lim: 4 exec/s: 0 rss: 66Mb\n", (17, None, None)),
        ("Traceback (most recent call last):\nModuleNotFoundError: No module named 'fuzzlib'\n", (None, None, None)),
    ],
    ids=["fuzzing", "replay without coverage", "never started"],
)
def test_parse_done_reads_the_last_done_line(text: str, expected: tuple[int | None, ...]) -> None:
    assert fuzzrun.parse_done(text) == expected


def test_findings_are_signature_files_and_libfuzzer_artifacts(tmp_path: Path) -> None:
    (tmp_path / "abc.txt").write_text("signature: Violation[nul-in-path]\ninput: b'x'\n", encoding="utf-8")
    (tmp_path / "abc.bin").write_bytes(b"x")
    (tmp_path / "def.txt").write_text("signature: ValueError @ workspace.py:86:parse\n", encoding="utf-8")
    (tmp_path / "timeout-0123456789abcdef").write_bytes(b"slow")
    (tmp_path / "slow-unit-0123456789abcdef").write_bytes(b"slow")
    (tmp_path / "fuzz.log").write_text("not a finding", encoding="utf-8")

    found = fuzzrun.read_findings(tmp_path, {"Violation[nul-in-path]": "the reason it stays"})

    assert [(f.signature, f.known) for f in found] == [
        ("Violation[nul-in-path]", "the reason it stays"),
        ("ValueError @ workspace.py:86:parse", None),
        ("libFuzzer slow-unit", None),
        ("libFuzzer timeout", None),
    ]
    assert found[0].input == str(tmp_path / "abc.bin")


def test_only_unknown_findings_are_new() -> None:
    outcome = Outcome("s/t", 30, 0, 10, 5, 3, "fuzz.log", [Finding("a", "a.bin"), Finding("b", "b.bin", known="why")])
    assert [f.signature for f in outcome.new] == ["a"]
    assert outcome.started
    assert Outcome("s/t", 30, 77, None, None, None, "fuzz.log", [Finding("libFuzzer crash", "crash-1")]).started
    assert not Outcome("s/t", 30, 1, None, None, None, "fuzz.log").started


def test_a_replay_runs_the_seeds_once_and_fuzzing_grows_its_own_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = Harness(fuzzrun.ROOT / "mcp-servers/media-processing/tests/fuzz", "workspace_uri")
    findings, corpus = tmp_path / "findings", tmp_path / "corpus"

    replay = fuzzrun.command(harness, findings, corpus, seconds=0, workers=4)
    fuzz = fuzzrun.command(harness, findings, corpus, seconds=60, workers=4)

    assert replay[:4] == [sys.executable, str(harness.path), str(harness.seeds), "-runs=0"]
    assert str(corpus) not in replay and not any(a.startswith("-fork") for a in replay)
    assert fuzz[2:5] == [str(corpus), str(harness.seeds), "-max_total_time=60"]
    assert "-fork=4" in fuzz and f"-artifact_prefix={findings}/" in fuzz
    monkeypatch.setenv("FUZZ_REPLAY", "1")
    assert fuzzrun.environment(harness, findings, replay=True)["FUZZ_REPLAY"] == "1"
    assert "FUZZ_REPLAY" not in fuzzrun.environment(harness, findings, replay=False)
    with pytest.raises(ValueError, match="seconds"):
        fuzzrun.command(harness, findings, corpus, seconds=-1, workers=1)
    with pytest.raises(ValueError, match="workers"):
        fuzzrun.command(harness, findings, corpus, seconds=10, workers=0)


def test_the_host_lock_is_exclusive_and_falls_back_on_unwritable_dir(tmp_path: Path) -> None:
    lock = tmp_path / "host.lock"
    held = fuzzrun.take_host_lock((lock,))
    try:
        with pytest.raises(fuzzrun.HostBusy, match="holds"):
            fuzzrun.take_host_lock((lock,))
    finally:
        fcntl.flock(held, fcntl.LOCK_UN)
        os.close(held)
    # Re-acquiring an existing lock succeeds without O_CREAT.
    reheld = fuzzrun.take_host_lock((lock,))
    try:
        assert lock.is_file()
    finally:
        fcntl.flock(reheld, fcntl.LOCK_UN)
        os.close(reheld)
    readonly = tmp_path / "readonly"
    readonly.mkdir()
    readonly.chmod(0o555)
    fallback = tmp_path / "fallback.lock"
    try:
        fd = fuzzrun.take_host_lock((readonly / "host.lock", fallback))
        try:
            assert fallback.is_file()
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
    finally:
        readonly.chmod(0o755)
    with pytest.raises(fuzzrun.HostBusy, match="no lock file"):
        fuzzrun.take_host_lock((tmp_path / "missing" / "host.lock",))


def test_the_report_is_written_again_from_the_outcome_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "workspace_uri"
    out.mkdir(parents=True)
    finding = Finding("Violation[escapes-root]", str(out / "findings" / "x.bin"), str(out / "findings" / "x.txt"))
    outcome = Outcome("media-processing/workspace_uri", 60, 0, 1234, 650, 120, str(out / "fuzz.log"), [finding])
    (out / "outcome.json").write_text(outcome.to_json(), encoding="utf-8")

    assert fuzzrun.main(["report", str(tmp_path)]) == 0

    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert capsys.readouterr().out.strip() == str(tmp_path / "report.md")
    assert "| `media-processing/workspace_uri` | 60 | 1,234 | 650 | 120 | 1 | 0 |" in report
    assert "**new**: `Violation[escapes-root]`" in report
    assert "input `workspace_uri/findings/x.bin`" in report
    assert Outcome.from_json(outcome.to_json()) == outcome


def test_aborted_outcome_without_done_line_is_reported(tmp_path: Path) -> None:
    finding = Finding("libFuzzer crash", str(tmp_path / "crash-1"))
    outcome = Outcome("media-processing/http_app", 30, 77, None, None, None, str(tmp_path / "fuzz.log"), [finding])
    report = fuzzrun.write_report(tmp_path, [outcome]).read_text(encoding="utf-8")
    assert "| `media-processing/http_app` | 30 | aborted |  |  | 1 | 0 |" in report
