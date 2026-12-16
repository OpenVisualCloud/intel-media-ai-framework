# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""open_run and the benchmark scenarios offline: the refusals (lock held, not a host view, shared cgroups), the
run folder (manifest, records, readings), and the scenarios run through pytester on the fakes."""

from __future__ import annotations

import fcntl
import gzip
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from hosttree import SESSION, FakeHost, container_id, scope

import maif_bench
import maif_bench.measure  # noqa: F401  # the module; maif_bench.measure is the function
from maif_bench import open_run, results
from maif_bench.results import Refused

measure: Any = sys.modules["maif_bench.measure"]  # the module (the package exports the function)


def _doc(name: str, project: str, service: str, pid: int, env: tuple[str, ...] = ()) -> dict[str, Any]:
    labels = {"com.docker.compose.project": project, "com.docker.compose.service": service}
    return {"Id": container_id(name), "Name": f"/{name}", "Image": "sha256:i", "RestartCount": 0,
            "Config": {"Image": f"{service}:1", "Labels": labels, "Env": list(env), "Cmd": ["serve"]},
            "State": {"Running": True, "Pid": pid, "StartedAt": "2026-01-01T00:00:00Z"},
            "HostConfig": {"RestartPolicy": {"Name": "always"}}, "NetworkSettings": {"Ports": {}}}  # fmt: skip


def _docker(docs: list[dict[str, Any]]) -> Any:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/containers/json":
            return httpx.Response(200, json=[{"Id": d["Id"], "Labels": d["Config"]["Labels"], "State": "running",
                                              "Names": [d["Name"]]} for d in docs])  # fmt: skip
        return httpx.Response(200, json=next(d for d in docs if d["Id"] == request.url.path.split("/")[2]))

    return results.stack.DockerApi(httpx.MockTransport(answer))


@pytest.fixture(name="world")
def world_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    host = FakeHost(tmp_path / "host")
    docs = [_doc("media-curation", "mcp-servers", "media-curation", 5000, ("CURATION_CALL_LOG=1",)),
            _doc("imf-langflow", "imf-langflow", "langflow", 5100)]  # fmt: skip
    for d in docs:
        host.cgroup(scope(d["Name"][1:]), 1_000_000)
        host.proc(d["State"]["Pid"], d["Name"][1:], scope(d["Name"][1:]))
    monkeypatch.setattr(results, "LOCKS", (tmp_path / "maif-bench.lock",))
    monkeypatch.setattr(results, "decide_mode", lambda paranoid: (None, "absent: perf is not installed"))
    monkeypatch.setattr(measure, "QUIET_POLL_S", 0.0)
    config = SimpleNamespace(checkout=tmp_path / "checkout", agent_tenant="local", langflow_api_key=None)
    return SimpleNamespace(host=host, docs=docs, endpoints=SimpleNamespace(config=config), root=tmp_path / "results")


def _open(world: SimpleNamespace) -> Any:
    return open_run(world.endpoints, world.root, roots=world.host.roots, docker=_docker(world.docs))


def test_a_run_writes_its_manifest_records_and_readings(world: SimpleNamespace) -> None:
    with _open(world) as run:
        with measure.measure("idle", run, case="idle", units=1.0, unit="s") as m:
            world.host.add_usage(scope("media-curation"), 500_000)
            m.deliver(1.0)
        run.save("note", {"x": 1})
    folder = next(world.root.iterdir())
    assert folder.name.endswith("_unknown")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["features"] == {"call-log": True, "florence-metrics": False, "deterministic": False}
    assert manifest["facts"]["stack"]["media-curation"] == scope("media-curation")
    assert "perf: absent: perf is not installed" in manifest["absences"] and "end" in manifest
    lines = [json.loads(x) for x in (folder / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [x["kind"] for x in lines] == ["block", "data"] and lines[0]["data"]["validity"]["status"] == "valid"
    with gzip.open(folder / "readings.jsonl.gz", "rt", encoding="utf-8") as stored:
        reading = json.loads(stored.readline())
    assert reading["seq"] == 0 and {c["name"] for c in reading["r1"]["cgroups"]} >= {"media-curation"}
    assert (folder / "series.jsonl.gz").exists()


def test_a_held_lock_is_refused(world: SimpleNamespace) -> None:
    with _open(world):
        with pytest.raises(Refused, match="holds"):
            with _open(world):
                pass


def test_a_container_pid_outside_this_proc_is_refused(world: SimpleNamespace) -> None:
    world.docs[0]["State"]["Pid"] = 5999
    with pytest.raises(Refused, match="pid namespace"):
        with _open(world):
            pass


def test_containers_sharing_the_login_scope_are_refused(world: SimpleNamespace) -> None:
    for d in world.docs:
        world.host.cgroup(f"{SESSION}/{container_id(d['Name'][1:])}")
        world.host.proc(d["State"]["Pid"], "x", SESSION)
    with pytest.raises(Refused):  # the cgroup names no container id, or the scope is shared
        with _open(world):
            pass


def test_a_missing_feature_fails_the_case_with_the_fix(world: SimpleNamespace) -> None:
    with _open(world) as run:
        with pytest.raises(results.Missing, match="IMF_DETERMINISTIC=1"):
            run.require("deterministic")
        with pytest.raises(results.Missing, match="llm role"):
            run.engine("llm")


# ------------------------------------------------------------------- the scenarios through pytester on the fakes

SCENARIOS = Path(__file__).resolve().parents[2] / "scenarios" / "bench"
FEATURES = {"call-log": True, "florence-metrics": True, "deterministic": True}
CASES = ("bench/test_80_curate.py", "bench/test_85_search.py", "bench/test_90_ask.py")
CONFTEST = """
import json, os
from pathlib import Path
import fakes
fakes.install(Path(os.environ["BENCH_FAKE_DIR"]), json.loads(os.environ["BENCH_FAKE"]))
pytest_plugins = ["maif_tests.plugin"]
"""


def _bench(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *args: str,
           **options: Any) -> tuple[pytest.RunResult, Path]:  # fmt: skip
    """Run the scenarios in a subprocess with maif_bench patched onto the fakes (fakes.install)."""
    shutil.copytree(SCENARIOS, pytester.path / "bench", ignore=shutil.ignore_patterns("__pycache__"))
    pytester.makeconftest(CONFTEST)
    options["features"] = {**FEATURES, **options.get("features", {})}
    monkeypatch.setenv("BENCH_FAKE_DIR", str(tmp_path))
    monkeypatch.setenv("BENCH_FAKE", json.dumps(options))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))
    return pytester.runpytest_subprocess(*args, "-p", "no:cacheprovider"), tmp_path / "run"


def _blocks(folder: Path) -> dict[str, dict[str, Any]]:
    lines = [json.loads(x) for x in (folder / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    return {x["name"]: x for x in lines if x["kind"] == "block"}


def test_curate_search_and_ask_run_on_the_fakes(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch,
                                                tmp_path: Path) -> None:  # fmt: skip
    result, folder = _bench(pytester, monkeypatch, tmp_path, *CASES)
    result.assert_outcomes(passed=6)
    blocks = _blocks(folder)
    assert set(blocks) == {"curate", "search", "ask.T2.1", "ask.T2.2", "ask.T2.3", "ask.T2.4"}
    assert {b["data"]["validity"]["status"] for b in blocks.values()} == {"valid"}
    assert blocks["curate"]["data"]["job"]["status"] == "succeeded" and len(blocks["curate"]["data"]["calls"]) == 3
    assert blocks["search"]["data"]["index_job"] == "cur_a" and len(blocks["search"]["data"]["probes"]) == 12
    assert blocks["ask.T2.1"]["counts"] == {"llm": {"requests": 2}} and len(blocks["ask.T2.1"]["data"]["spans"]) == 3


def test_one_question_by_id(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result, folder = _bench(pytester, monkeypatch, tmp_path, "bench/test_90_ask.py::test_ask[T2.1]")
    result.assert_outcomes(passed=1)
    assert set(_blocks(folder)) == {"ask.T2.1"}


def test_a_missing_feature_exits_1_with_the_fix(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch,
                                                tmp_path: Path) -> None:  # fmt: skip
    result, _ = _bench(pytester, monkeypatch, tmp_path, CASES[0], features={"call-log": False})
    assert result.ret == 1 and "IMF_CALL_LOG=1" in result.stdout.str()


def test_a_refusal_exits_4(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result, _ = _bench(pytester, monkeypatch, tmp_path, CASES[0], refuse="the lock is held")
    assert result.ret == 4 and "the lock is held" in result.stdout.str()


def test_a_tool_error_in_retrieve_evidence_fails_loudly(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch,
                                                        tmp_path: Path) -> None:  # fmt: skip
    result, _ = _bench(pytester, monkeypatch, tmp_path, CASES[0], evidence_error=True)
    assert result.ret == 1 and "the index is unavailable" in result.stdout.str()


def _protected_regular(monkeypatch: pytest.MonkeyPatch) -> None:
    """fs.protected_regular=2 in a sticky directory: O_CREAT on an existing file owned by another user is EACCES."""
    real = os.open

    def opener(path: Any, flags: int, *args: Any, **kw: Any) -> int:
        if flags & os.O_CREAT and not flags & os.O_EXCL and Path(path).exists():
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, flags, *args, **kw)

    monkeypatch.setattr(os, "open", opener)


def test_the_lock_of_another_user_is_opened_not_recreated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first, second = tmp_path / "run.lock", tmp_path / "tmp.lock"
    _protected_regular(monkeypatch)
    fd = results.take_lock((first, second))  # created with O_EXCL, mode 0666
    assert first.stat().st_mode & 0o777 == 0o666 and not second.exists()
    with pytest.raises(Refused, match=str(first)):  # the second user meets the held lock, not a second lock file
        results.take_lock((first, second))
    os.close(fd)
    os.close(results.take_lock((first, second)))  # free again: the same file, never the fallback
    assert not second.exists()


def test_the_lock_falls_back_only_when_its_directory_is_unusable(tmp_path: Path) -> None:
    fd = results.take_lock((tmp_path / "missing" / "a.lock", tmp_path / "b.lock"))
    os.close(fd)
    assert (tmp_path / "b.lock").exists()


def test_open_run_takes_the_lock_it_is_given_not_the_host_s(world: SimpleNamespace, tmp_path: Path) -> None:
    with _open(world):
        assert (tmp_path / "maif-bench.lock").exists()


def test_a_benchmark_waits_for_the_stack_lock_an_e2e_run_holds(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Benchmarks and e2e sessions share maif_tests' stack lock, so the two never run on one stack at once."""
    inputs = tmp_path / "workspace" / "inputs"
    inputs.mkdir(parents=True)
    monkeypatch.setenv("MAIF_TIMEOUT_SCALE", "0.001")  # the lock wait: 900 s x 0.001
    fd = os.open(inputs / ".maif-test.lock", os.O_RDONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        result, _ = _bench(pytester, monkeypatch, tmp_path, "bench/test_10_idle.py")
    finally:
        os.close(fd)
    assert "another run holds the stack lock" in result.stdout.str()
