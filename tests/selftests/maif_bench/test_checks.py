# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""checks.py on readings of a synthetic host: W1 (foreign host load, the harness tree, daemon cgroups counted
once), W2 (engine requests the bench did not send), the restart check, and the call-log rules of curate."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from hosttree import SESSION, USER_SERVICE, FakeHost, container_id, scope

from maif_bench import checks
from maif_bench.readings import read_edge
from maif_bench.records import FORMAT_VERSION, Engine, Reading, Record, RunFacts, reading_from, to_json
from maif_bench.stack import Container, shared_cgroups

HARNESS = 500  # the fake pytest process
SPAN_S = 10.0  # every test's reading span
TICKS = 100  # USER_HZ


def _record(**kw: object) -> Record:
    base: dict[str, object] = {
        "version": FORMAT_VERSION, "seq": 0, "name": "idle", "case": "idle", "started_wall": 0.0, "t0": 1.0,
        "t1": SPAN_S - 1.0, "acks_s": (0.0, 0.0), "quiet_s": (0.0, 0.0), "engines": {}, "counts": {}, "busy": [],
        "units": 0.0, "unit": "s", "perf": "absent", "data": {},
    }  # fmt: skip
    return Record(**{**base, **kw})  # type: ignore[arg-type]


@pytest.fixture(name="host")
def host_fixture(tmp_path: Path) -> FakeHost:
    host = FakeHost(tmp_path)  # 16 CPUs: the W1 bound is 2 cores
    host.cgroup(SESSION)
    host.proc(HARNESS, "pytest", SESSION, ppid=400)
    host.proc(400, "bash", SESSION)
    for name in ("vllm-llm", "media-curation"):
        host.cgroup(scope(name))
        host.proc(4000 + len(name), name, scope(name))
    host.cgroup("system.slice/docker.service")
    host.proc(300, "dockerd", "system.slice/docker.service")
    return host


STACK = {"vllm-llm": scope("vllm-llm"), "media-curation": scope("media-curation")}
FACTS = RunFacts(online_cpus=16, stack=STACK, engines={"llm": "vllm-llm"}, metrics=("vllm-llm",))


def _edges(host: FakeHost, between, stack=None, engines=((), ())) -> tuple[Reading, Reading]:  # noqa: ANN001
    stack, threads = stack or STACK, ("vllm-llm",)
    r0 = read_edge(host.roots, stack, None, HARNESS, threads)
    r0 = dataclasses.replace(r0, mono_s=0.0, read_s=0.01, ticks_per_s=TICKS)
    between()
    r1 = read_edge(host.roots, stack, None, HARNESS, threads)
    r1 = dataclasses.replace(r1, mono_s=SPAN_S, read_s=0.01, ticks_per_s=TICKS)
    return dataclasses.replace(r0, engines=engines[0]), dataclasses.replace(r1, engines=engines[1])


def _w1(host: FakeHost, between, stack=None) -> checks.W1:  # noqa: ANN001
    stack = stack or STACK
    r0, r1 = _edges(host, between, stack)
    return checks.w1(_record(), r0, r1, dataclasses.replace(FACTS, stack=stack))


def test_w1_a_busy_pid_in_the_login_scope_is_foreign_and_named(host: FakeHost) -> None:
    host.proc(900, "stress", SESSION)
    found = _w1(host, lambda: host.run(900, 3 * TICKS * int(SPAN_S)))
    assert found.foreign == pytest.approx(3.0)
    assert found.bad and "stress" in found.bad


def test_w1_the_stack_and_its_daemon_are_not_foreign(host: FakeHost) -> None:
    def work() -> None:
        host.run(4008, 5 * TICKS * int(SPAN_S))  # vllm-llm
        host.run(300, TICKS * int(SPAN_S))  # dockerd

    found = _w1(host, work)
    assert found.foreign == pytest.approx(0.0, abs=1e-6)
    assert found.daemon_cores == pytest.approx(1.0) and found.bad is None


def test_w1_a_sudo_perf_grandchild_is_harness(host: FakeHost) -> None:
    host.proc(600, "sudo", SESSION, ppid=HARNESS)
    host.proc(601, "perf", SESSION, ppid=600)
    found = _w1(host, lambda: host.run(601, 4 * TICKS * int(SPAN_S)))
    assert found.foreign == pytest.approx(0.0, abs=1e-6)
    assert found.harness_cores == pytest.approx(4.0)


def test_w1_a_reaped_childs_cpu_before_r0_is_not_subtracted(host: FakeHost) -> None:
    host.proc(610, "ffmpeg", SESSION, ppid=HARNESS, cpu=50 * TICKS)  # 50 s before R0
    host.proc(900, "stress", SESSION)

    def work() -> None:
        host.run(610, 2 * TICKS * int(SPAN_S))
        host.reap(610)
        host.run(900, 3 * TICKS * int(SPAN_S))

    found = _w1(host, work)
    assert found.harness_cores == pytest.approx(2.0)
    assert found.foreign == pytest.approx(3.0)


def test_w1_a_daemonized_child_is_foreign(host: FakeHost) -> None:
    host.proc(620, "server", SESSION, ppid=HARNESS)

    def work() -> None:
        host.proc(620, "server", SESSION, ppid=1)
        host.run(620, 3 * TICKS * int(SPAN_S))

    assert _w1(host, work).foreign == pytest.approx(3.0)


def test_w1_cgroupfs_driver_containers_below_the_daemon_are_subtracted_once(host: FakeHost) -> None:
    host.cgroup("docker")
    host.proc(310, "dockerd", "docker")
    stack = {"a": f"docker/{container_id('a')}", "b": f"docker/{container_id('b')}"}
    for i, (name, path) in enumerate(stack.items()):
        host.cgroup(path)
        host.proc(5000 + i, name, path)

    def work() -> None:
        host.run(5000, 2 * TICKS * int(SPAN_S))
        host.run(5001, 2 * TICKS * int(SPAN_S))
        host.run(310, TICKS * int(SPAN_S))

    found = _w1(host, work, stack)
    assert found.foreign == pytest.approx(0.0, abs=1e-6)


def test_w1_a_daemon_cgroup_holding_a_foreign_process_is_not_subtracted(host: FakeHost) -> None:
    host.proc(320, "stress", "system.slice/docker.service")
    found = _w1(host, lambda: host.run(320, 3 * TICKS * int(SPAN_S)))
    assert found.foreign == pytest.approx(3.0) and found.daemon_cores == 0.0
    assert found.bad and "stress" in found.bad


def test_w1_the_bound_is_two_cores_or_two_percent_of_the_cpus(host: FakeHost) -> None:
    host.proc(900, "stress", SESSION)
    assert _w1(host, lambda: host.run(900, int(1.9 * TICKS * SPAN_S))).bad is None
    assert _w1(host, lambda: host.run(900, int(2.1 * TICKS * SPAN_S))).bad is not None
    assert checks.w1_bound(256) == pytest.approx(5.12)


def test_w1_a_reading_inside_the_window_fails(host: FakeHost) -> None:
    r0, r1 = _edges(host, lambda: None)
    assert "inside" in (checks.w1(_record(t0=0.005), r0, r1, FACTS).bad or "")


def test_containers_in_the_login_scope_are_refused() -> None:
    """Rootless Docker started from a shell: the containers share the session scope with the harness."""

    def c(name: str, cgroup: str) -> Container:
        return Container(name, "p", name, "", "id", 1, cgroup, "", "", "", 0, False, (), {})

    assert shared_cgroups((c("a", SESSION), c("b", SESSION)), set(), SESSION)
    assert shared_cgroups((c("a", f"{USER_SERVICE}/docker.service"),), {f"{USER_SERVICE}/docker.service"}, SESSION)
    assert not shared_cgroups((c("a", scope("a")), c("b", scope("b"))), set(), SESSION)


# ------------------------------------------------------------------------------------------------ W2


def _engine(requests: dict[str, float], running: float = 0, tokens: tuple[float, float] = (0, 0)) -> Engine:
    samples = {f'vllm:request_success_total{{finished_reason="{r}"}}': v for r, v in requests.items()}
    samples |= {"vllm:num_requests_running": running, "vllm:num_requests_waiting": 0.0}
    samples |= {"vllm:prompt_tokens_total": tokens[0], "vllm:generation_tokens_total": tokens[1]}
    return Engine("vllm-llm", samples)


def _w2(record: Record, e0: Engine | None, e1: Engine | None) -> checks.Validity:
    r = Reading(0.0, 0.0, 0.0, TICKS, 0, (), (), (), ())
    r0, r1 = dataclasses.replace(r, engines=(e0,) if e0 else ()), dataclasses.replace(r, engines=(e1,) if e1 else ())
    return checks.validate(record, r0, dataclasses.replace(r1, mono_s=SPAN_S), FACTS)


def _counted(n: int, **kw: object) -> Record:
    counts = {"llm": {"requests": n, "by_reason": {"length": n}, "prompt_tokens": 10 * n, "generation_tokens": n}}
    return _record(name="llm.decode", case="llm", engines={"llm": "counted"}, counts=counts, **kw)


def test_w2_exact_counts_pass_and_another_client_fails() -> None:
    assert _w2(_counted(3), _engine({}), _engine({"length": 3}, tokens=(30, 3))).status == "valid"
    moved = _w2(_counted(3), _engine({}), _engine({"length": 4}, tokens=(40, 4)))
    assert moved.status == "invalid" and any("length" in r for r in moved.reasons)


def test_w2_an_engine_that_is_not_declared_must_not_move() -> None:
    found = _w2(_record(), _engine({}), _engine({"stop": 1}))
    assert found.status == "invalid" and any("another client" in r for r in found.reasons)


def test_w2_busy_at_either_edge_fails_and_a_product_engine_may_move() -> None:
    assert _w2(_counted(1), _engine({}, running=1), _engine({"length": 1}, tokens=(10, 1))).status == "invalid"
    product = _record(case="curate", engines={"llm": "product"})
    assert _w2(product, _engine({}), _engine({"stop": 7})).status == "valid"
    assert _w2(product, _engine({}), _engine({"stop": 7}, running=1)).status == "invalid"


def test_w2_a_counted_engine_without_a_count_or_without_metrics() -> None:
    silent = _record(engines={"llm": "counted"})
    assert "no declared count" in " ".join(_w2(silent, _engine({}), _engine({})).reasons)
    assert _w2(_counted(1), None, None).status == "unverified"


def test_w2_ask_compares_requests_with_llm_spans() -> None:
    answer = {"question": "T1", "text": "At 0:05.", "finished_reasons": ["stop"]}
    ask = _record(case="ask", engines={"llm": "counted"}, counts={"llm": {"requests": 2}}, data={"answer": answer})
    assert _w2(ask, _engine({}), _engine({"stop": 2}, tokens=(5, 5))).status == "valid"
    assert _w2(ask, _engine({}), _engine({"stop": 3}, tokens=(5, 5))).status == "invalid"


def test_w2_quiet_that_timed_out_names_the_busy_engine() -> None:
    found = _w2(_counted(1, quiet=(None, "busy: vllm-llm")), _engine({}), _engine({"length": 1}, tokens=(10, 1)))
    assert found.status == "invalid" and any("vllm-llm" in r for r in found.reasons)


# ------------------------------------------------------------------------------------------------ W4

LLM, WORKER = 4008, 4100  # the engine's main process and a worker process it started (vLLM's EngineCore)
THREADS = ((LLM, LLM), (WORKER, WORKER), (WORKER, WORKER + 1))  # (pid, tid)


def _w4(host: FakeHost, wait_ns: int, record: Record | None = None) -> tuple[checks.Validity, Reading, Reading]:
    """The engine's three threads each run 1 s in the block; the worker's second thread waits ``wait_ns``."""
    host.proc(WORKER, "VLLM::EngineCor", scope("vllm-llm"), ppid=LLM)
    for pid, tid in THREADS:
        host.thread(pid, tid, 5 * 10**9, 10**7)

    def work() -> None:
        for pid, tid in THREADS:
            host.thread(pid, tid, 6 * 10**9, 10**7 + (wait_ns if tid == WORKER + 1 else 0))

    engines = ((_engine({}),), (_engine({"length": 1}, tokens=(10, 1)),))
    r0, r1 = _edges(host, work, engines=engines)
    return checks.validate(record or _counted(1), r0, r1, FACTS), r0, r1


def test_w4_the_measured_engines_threads_waiting_for_cpu_make_the_block_invalid(host: FakeHost) -> None:
    found, _, _ = _w4(host, 54 * 10**6)  # 0.054 s of 3 s: a foreign task on the engine's CPUs (calibrated 0.018)
    assert found.status == "invalid"
    reason = next(r for r in found.reasons if r.startswith("W4:"))
    assert "vllm-llm" in reason and "0.0180" in reason and "bound 0.005" in reason
    assert "waits on, or runs on, the engine's CPUs" in reason and "run again" in reason


def test_w4_run_delay_within_the_bound_is_valid_and_a_product_engine_is_not_checked(host: FakeHost) -> None:
    found, _, _ = _w4(host, 6 * 10**6)  # 0.002: an A/A run
    assert found.status == "valid" and not any(r.startswith("W4") for r in found.reasons)
    product, _, _ = _w4(host, 54 * 10**6, _record(case="search", engines={"llm": "product"}))
    assert not any(r.startswith("W4") for r in product.reasons)


def test_w4_counts_only_the_busy_threads_so_an_idle_thread_waiting_behind_them_is_not_a_foreign_task(
    host: FakeHost,
) -> None:
    idle = (WORKER, WORKER + 2)  # vLLM's gloo_tcp_loop: pinned to a busy compute thread's CPU, it barely runs
    host.proc(WORKER, "VLLM::EngineCor", scope("vllm-llm"), ppid=LLM)
    for pid, tid in (*THREADS, idle):
        host.thread(pid, tid, 5 * 10**9, 10**7)

    def work() -> None:  # the busy threads 1 s each, 2 ms waiting; the idle one 10 ms (0.3 %), 90 ms waiting
        for pid, tid in THREADS:
            host.thread(pid, tid, 6 * 10**9, 10**7 + 2 * 10**6)
        host.thread(*idle, 5 * 10**9 + 10**7, 10**7 + 9 * 10**7)

    engines = ((_engine({}),), (_engine({"length": 1}, tokens=(10, 1)),))
    r0, r1 = _edges(host, work, engines=engines)
    assert checks.cpu_wait(r0, r1, "vllm-llm") == pytest.approx(0.002)  # all four threads: 0.032
    found = checks.validate(_counted(1), r0, r1, FACTS)
    assert found.status == "valid" and not any(r.startswith("W4") for r in found.reasons)


def test_w4_threads_that_cannot_be_read_are_absent_with_no_verdict(host: FakeHost) -> None:
    with (host.roots.cgroup / scope("vllm-llm") / "cgroup.procs").open("a", encoding="utf-8") as procs:
        procs.write("4999\n")  # a pid that exited between cgroup.procs and /proc
    r0, r1 = _edges(host, lambda: None, engines=((_engine({}),), (_engine({"length": 1}, tokens=(10, 1)),)))
    assert r0.threads == {"vllm-llm": ()} and checks.cpu_wait(r0, r1, "vllm-llm") is None
    found = checks.validate(_counted(1), r0, r1, FACTS)
    assert found.status == "valid" and not any("W4" in r for r in found.reasons)
    assert checks.cpu_wait(r0, dataclasses.replace(r1, threads={}), "vllm-llm") is None  # an old reading


# ------------------------------------------------------------------------------------------- restart, curate


def test_a_recreated_cgroup_is_a_restart(host: FakeHost) -> None:
    r0, r1 = _edges(host, lambda: host.recreate(scope("vllm-llm")))
    found = checks.validate(_record(), r0, r1, FACTS)
    assert found.status == "failed" and "restarted" in " ".join(found.reasons)


def _curate(calls: list[dict[str, object]], progress: dict[str, dict[str, int]]) -> Record:
    job = {"job_id": "cur_a", "status": "succeeded", "progress": progress}
    return _record(name="curate", case="curate", t0=100.0, t1=200.0, data={"job": job, "calls": calls})


def _call(job: str, unit: str, start: float, end: float) -> dict[str, object]:
    return {"job": job, "unit": unit, "stage": "caption", "start_s": start, "end_s": end, "status": "ok"}


def test_curate_another_jobs_call_inside_the_block_makes_it_invalid() -> None:
    own = [_call("cur_a", "frames:0000", 110, 120), _call("cur_a", "frames:0001", 120, 130)]
    progress = {"frames": {"done": 2, "total": 2}}
    assert not checks.curate_problems(_curate(own, progress))
    outside = own + [_call("cur_b", "frames:0000", 50, 90)]
    assert not checks.curate_problems(_curate(outside, progress))
    foreign = own + [_call("cur_b", "frames:0000", 150, 160)]
    assert "cur_b" in " ".join(checks.curate_problems(_curate(foreign, progress)))


def test_curate_a_call_log_that_misses_finished_units_is_incomplete() -> None:
    calls = [_call("cur_a", "frames:0000", 110, 120)]
    problems = checks.curate_problems(_curate(calls, {"frames": {"done": 2, "total": 2}}))
    assert "call log incomplete" in " ".join(problems)


def test_a_rule_change_re_applies_to_an_old_record(host: FakeHost, monkeypatch: pytest.MonkeyPatch) -> None:
    host.proc(900, "stress", SESSION)
    r0, r1 = _edges(host, lambda: host.run(900, 3 * TICKS * int(SPAN_S)))
    assert checks.validate(_record(), r0, r1, FACTS).status == "invalid"
    monkeypatch.setattr(checks, "W1_FLOOR_CORES", 4.0)
    assert checks.validate(_record(), r0, r1, FACTS).status == "valid"


def test_a_healthcheck_with_a_lower_pid_after_pid_wrap_is_not_a_restart(host: FakeHost) -> None:
    r0, r1 = _edges(host, lambda: host.proc(100, "healthcheck", scope("vllm-llm")))  # pids wrapped: 100 < 4008
    found = checks.validate(_record(), r0, r1, FACTS)
    assert "restarted" not in " ".join(found.reasons)


def test_an_old_reading_with_container_pids_still_loads(host: FakeHost) -> None:
    r0, _ = _edges(host, lambda: None)
    stored = {**to_json(r0), "container_pids": {"vllm-llm": 4008}}
    assert to_json(reading_from(stored)) == to_json(r0)


def test_w1_a_rootless_docker_daemon_cgroup_qualifies_with_rootlesskits_exe(tmp_path: Path) -> None:
    """The layout of rootless Docker under systemd delegation: rootlesskit, its re-executed child ``exe`` (the
    parent of dockerd), slirp4netns, containerd and docker-proxy, all in the user's docker.service."""
    host = FakeHost(tmp_path)
    unit = f"{USER_SERVICE}/app.slice/docker.service"
    host.cgroup(SESSION)
    host.proc(HARNESS, "pytest", SESSION, ppid=400)
    stack = {"vllm-llm": f"{USER_SERVICE}/user.slice/docker-{container_id('vllm-llm')}.scope"}  # beside the unit
    host.cgroup(unit)
    host.cgroup(stack["vllm-llm"])
    host.proc(4008, "vllm-llm", stack["vllm-llm"])
    comms = ("rootlesskit", "exe", "dockerd", "containerd", "slirp4netns", "docker-proxy", "containerd-shim")
    for pid, comm in zip(range(300, 307), comms):
        host.proc(pid, comm, unit, ppid=pid - 1 if comm in ("exe", "dockerd") else 299 if pid > 300 else 1)

    def work() -> None:
        host.run(300, TICKS * int(SPAN_S) // 2)
        host.run(302, TICKS * int(SPAN_S))  # dockerd

    found = _w1(host, work, stack)
    assert found.daemon_cores == pytest.approx(1.5) and found.foreign == pytest.approx(0.0, abs=1e-6)
    assert found.bad is None


def test_w1_an_exe_that_is_not_rootlesskits_child_disqualifies_the_daemon_cgroup(host: FakeHost) -> None:
    host.proc(310, "exe", "system.slice/docker.service", ppid=1)  # not below a rootlesskit
    found = _w1(host, lambda: host.run(300, TICKS * int(SPAN_S)))
    assert found.daemon_cores == 0.0 and found.foreign == pytest.approx(1.0)


def test_w4_a_block_where_the_threads_ran_less_than_the_floor_has_a_value_and_no_verdict(host: FakeHost) -> None:
    host.proc(WORKER, "VLLM::EngineCor", scope("vllm-llm"), ppid=LLM)
    for pid, tid in THREADS:
        host.thread(pid, tid, 5 * 10**9, 10**7)

    def work() -> None:  # 0.3 core-s in all, 30 % of it waiting: noise on so little run time
        for pid, tid in THREADS:
            host.thread(pid, tid, 5 * 10**9 + 10**8, 10**7 + 3 * 10**7)

    engines = ((_engine({}),), (_engine({"length": 1}, tokens=(10, 1)),))
    r0, r1 = _edges(host, work, engines=engines)
    assert checks.cpu_wait(r0, r1, "vllm-llm") == pytest.approx(0.3)
    found = checks.validate(_counted(1), r0, r1, FACTS)
    assert found.status == "valid" and not any("W4" in r for r in found.reasons)


def test_w4_a_negative_delta_is_invalid_data_so_cpu_wait_is_absent(host: FakeHost) -> None:
    _, r0, r1 = _w4(host, 54 * 10**6)
    assert checks.cpu_wait(r0, r1, "vllm-llm") == pytest.approx(0.018)
    tid, run, wait = r1.threads["vllm-llm"][0]
    for bad in ((tid, run, wait - 10**9), (tid, run - 2 * 10**9, wait)):  # the counters went backwards (a reused tid)
        rest = r1.threads["vllm-llm"][1:]
        assert checks.cpu_wait(r0, dataclasses.replace(r1, threads={"vllm-llm": (bad, *rest)}), "vllm-llm") is None
