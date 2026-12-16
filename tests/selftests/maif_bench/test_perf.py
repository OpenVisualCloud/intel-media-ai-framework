# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""perf.py: the totals parser (both layouts, no time column), IMC instance scaling, the mode decision, and a block's
two sessions against the fake perf (ping, enable, disable, SIGINT totals, a lost session)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fakes import fake_perf

from maif_bench import perf

CORE = """# started on Thu Nov 26 10:00:00 2026

1200,,cycles,system.slice/docker-a.scope,2000000000,100.00,,
3400,,instructions,system.slice/docker-a.scope,1000000000,50.00,2.83,insn per cycle
<not counted>,,cache-misses,system.slice/docker-a.scope,0,0.00,,
"""
IMC = """S0,64,1536.25,MiB,uncore_imc/cas_count_read/,8000000000,100.00,,
S1,64,512.5,MiB,uncore_imc/cas_count_write/,8000000000,100.00,,
"""


def test_totals_parse_per_cgroup_rows_and_their_multiplexing() -> None:
    found = perf.parse_totals(CORE)
    assert found == {
        "system.slice/docker-a.scope": {"cycles": [1200.0, 2e9, 2e9], "instructions": [3400.0, 1e9, 2e9]},
    }


def test_totals_parse_per_socket_rows_and_divide_times_by_the_imc_instances() -> None:
    found = perf.parse_totals(IMC, {"S0": 4, "S1": 4})
    assert found["S0"]["cas_count_read"] == [1536.25, 2e9, 2e9]
    assert found["S1"]["cas_count_write"][0] == 512.5


def _runs(ok: set[str]):  # noqa: ANN202
    def runs(argv: list[str]) -> tuple[bool, str]:
        if argv == ["perf", "--version"]:
            return True, "perf version 6.8.12"
        return " ".join(argv[:4]) in ok, "denied"

    return runs


def _trial(ok: set[tuple[str, ...]]):  # noqa: ANN202
    why = "imc: perf stat exited: event syntax error: 'uncore_imc/cas_count_read/'"
    return lambda prefix: None if prefix in ok else why


def test_the_mode_is_the_first_prefix_that_runs_a_block_s_sessions_else_absent() -> None:
    which, no_imc = {"perf": "/usr/bin/perf", "sudo": "/usr/bin/sudo"}.get, ((), {})
    sudo = ("sudo", "-n", "perf")
    found = perf.decide_mode(0, which, _runs(set()), imc=no_imc, trial=_trial({("perf",)}))
    assert found == (("perf",), "perf (perf version 6.8.12)")
    found = perf.decide_mode(2, which, _runs({"sudo -n -l perf"}), imc=no_imc, trial=_trial({sudo}))
    assert found == (sudo, "sudo -n perf (perf version 6.8.12)")
    prefix, why = perf.decide_mode(2, which, _runs(set()), imc=no_imc, trial=_trial({sudo}))  # no NOPASSWD rule
    assert prefix is None and why.startswith("absent:") and "perf_event_paranoid=2" in why
    assert perf.decide_mode(0, {}.get, _runs(set()))[1] == "absent: perf is not installed"


def test_a_host_where_perf_counts_cycles_but_not_the_imc_events_is_absent_not_lost() -> None:
    """B5: ``perf stat -e cycles true`` succeeds, but the blocks' IMC session cannot start: absent (exit 0)."""
    which = {"perf": "/usr/bin/perf", "sudo": "/usr/bin/sudo"}.get
    prefix, why = perf.decide_mode(0, which, _runs({"perf stat -a -x,"}), imc=(("cas_count_read",), {}),
                                   trial=_trial(set()))  # fmt: skip
    assert prefix is None and why.startswith("absent:") and "event syntax error" in why


def test_the_trial_runs_the_blocks_argv_through_the_protocol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    argvs: list[list[str]] = []
    popen = perf.subprocess.Popen

    def spy(cmd: list[str], **kwargs: Any) -> Any:
        argvs.append(cmd)
        return popen(cmd, **kwargs)  # pylint: disable=consider-using-with

    monkeypatch.setattr(perf.subprocess, "Popen", spy)
    monkeypatch.setattr(perf.host, "cgroup_of", lambda text: "user.slice/bench")  # a CI runner may sit in the root
    assert perf._trial(fake_perf(tmp_path), ("cas_count_read",), {"S0": 2}) is None  # pylint: disable=protected-access
    assert len(argvs) == 2 and "uncore_imc/cas_count_read/" in argvs[1][-1]
    assert {"-D", "--control", "-o", "--for-each-cgroup"} <= set(argvs[0])
    monkeypatch.setenv("FAKE_PERF_MODE", "exit")
    why = perf._trial(fake_perf(tmp_path), (), {})  # pylint: disable=protected-access
    assert why is not None and "refused" in why


def _block(tmp_path: Path) -> perf.Perf:
    return perf.Perf(fake_perf(tmp_path), ("cg/a", "cg/b"), ("cas_count_read", "cas_count_write"), {"S0": 2, "S1": 2})


def test_a_block_pings_enables_disables_and_reads_totals_on_sigint(tmp_path: Path) -> None:
    block = _block(tmp_path)
    block.start()
    assert block.enable() < perf.ACK_TIMEOUT_S
    assert block.disable() < perf.ACK_TIMEOUT_S
    totals = block.stop()
    assert set(totals) == {"core", "imc"}
    assert totals["core"].values["cg/b"]["instructions"][0] == 2000.0
    assert totals["imc"].values["S1"]["cas_count_write"][0] == 1024.0


@pytest.mark.parametrize("mode", ["late-enable", "no-ping", "exit"])
def test_a_session_without_its_ack_is_lost_and_abandoned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         mode: str) -> None:  # fmt: skip
    monkeypatch.setenv("FAKE_PERF_MODE", mode)
    monkeypatch.setattr(perf, "ACK_TIMEOUT_S", 0.3)
    monkeypatch.setattr(perf, "START_TIMEOUT_S", 0.5)
    block = _block(tmp_path)
    with pytest.raises(perf.PerfLost):
        block.start()
        block.enable()
    sessions = list(block.sessions)
    assert not block.stop(collect=False)  # abandoned: nothing collected, every process gone
    assert all(s.proc.poll() is not None and not s.tmp.exists() for s in sessions)


def test_perf_that_ignores_sigint_is_killed_and_lost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_PERF_MODE", "hang")
    monkeypatch.setattr(perf, "EXIT_TIMEOUT_S", 0.3)
    block = _block(tmp_path)
    block.start()
    with pytest.raises(perf.PerfLost, match="did not exit"):
        block.stop()


def test_perf_killed_after_ping_is_lost_not_a_broken_pipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(perf, "ACK_TIMEOUT_S", 5.0)
    block = _block(tmp_path)
    block.start()
    for s in block.sessions:
        s.proc.kill()
        s.proc.wait()
    began = time.monotonic()
    with pytest.raises(perf.PerfLost, match="exited"):
        block.disable()
    assert time.monotonic() - began < 1.0
    assert not block.stop(collect=False)


def test_perf_dying_while_its_ack_is_awaited_is_lost_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_PERF_MODE", "late-enable")  # perf reads "enable" but never acks it
    monkeypatch.setattr(perf, "ACK_TIMEOUT_S", 5.0)
    block = _block(tmp_path)
    block.start()
    threading.Timer(0.2, lambda: [s.proc.kill() for s in block.sessions]).start()
    began = time.monotonic()
    with pytest.raises(perf.PerfLost, match="exited"):
        block.enable()
    assert time.monotonic() - began < 2.0  # the ack fifo at EOF ends the wait, it does not spin to the timeout
    block.stop(collect=False)


def test_a_write_to_a_perf_that_is_gone_is_lost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    block = _block(tmp_path)
    block.start()
    session = block.sessions[0]
    session.proc.kill()
    session.proc.wait()
    monkeypatch.setattr(session.proc, "poll", lambda: None)  # not reaped yet: the write meets no reader
    with pytest.raises(perf.PerfLost, match="exited"):
        session.send("disable")
    monkeypatch.undo()
    block.stop(collect=False)


def test_a_ctrl_c_while_perf_starts_leaves_no_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(perf.tempfile, "tempdir", str(tmp_path))
    spawned: list[Any] = []
    popen = perf.subprocess.Popen

    def spy(*args: Any, **kwargs: Any) -> Any:
        spawned.append(popen(*args, **kwargs))  # pylint: disable=consider-using-with
        return spawned[-1]

    def interrupted(*_: Any) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(perf.subprocess, "Popen", spy)
    monkeypatch.setattr(perf._Session, "_open_ctl", interrupted)  # pylint: disable=protected-access
    with pytest.raises(KeyboardInterrupt):
        _block(tmp_path).start()
    assert len(spawned) == 1 and spawned[0].poll() is not None
    assert not list(tmp_path.glob("maif-bench-perf-*"))


def test_perf_that_cannot_be_spawned_is_lost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(perf.tempfile, "tempdir", str(tmp_path))
    block = perf.Perf((str(tmp_path / "no-such-perf"),), ("cg/a",), (), {})
    with pytest.raises(perf.PerfLost, match="did not start"):
        block.start()
    assert not list(tmp_path.glob("maif-bench-perf-*"))


def test_a_ctrl_c_while_one_session_exits_still_stops_the_other(tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    block = _block(tmp_path)
    block.start()
    first, second = block.sessions

    def interrupted(*_: Any, **__: Any) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(first.proc, "wait", interrupted)
    with pytest.raises(KeyboardInterrupt):
        block.stop()
    monkeypatch.undo()
    first.proc.wait(timeout=5)  # both had their SIGINT: neither is left counting
    second.proc.wait(timeout=5)
    assert not first.tmp.exists() and not second.tmp.exists()


def test_a_command_reaches_both_sessions_before_any_ack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    block = _block(tmp_path)
    block.start()
    fds = {s.ctl_fd: f"send {s.kind}" for s in block.sessions} | {s.ack_fd: f"ack {s.kind}" for s in block.sessions}
    steps: list[str] = []
    write, select = perf.os.write, perf.select.select

    def spy_write(fd: int, data: bytes) -> int:
        steps.append(fds[fd])
        return write(fd, data)

    def spy_select(rlist: list[int], *rest: Any) -> Any:
        steps.append(fds[rlist[0]])
        return select(rlist, *rest)

    monkeypatch.setattr(perf.os, "write", spy_write)
    monkeypatch.setattr(perf.select, "select", spy_select)
    block.enable()
    monkeypatch.undo()
    block.stop()
    # #14 perf.py _all: send to every session, then wait for each ack; the IMC session counts the same span as the
    # core session, not one core ack later
    assert [x for i, x in enumerate(steps) if x not in steps[:i]] == ["send core", "send imc", "ack core", "ack imc"]


def test_perf_that_ignores_sigint_gets_sigterm_before_sigkill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Under ``sudo -n perf`` a SIGKILL reaches only sudo and leaves the root perf counting; sudo relays SIGTERM."""
    monkeypatch.setenv("FAKE_PERF_MODE", "hang")
    monkeypatch.setattr(perf, "EXIT_TIMEOUT_S", 0.3)
    block = _block(tmp_path)
    block.start()
    sent: list[str] = []
    for s in block.sessions:
        for name in ("terminate", "kill"):
            real = getattr(s.proc, name)
            setattr(s.proc, name, lambda real=real, name=name: (sent.append(name), real())[1])
    n = len(block.sessions)
    with pytest.raises(perf.PerfLost, match="did not exit"):
        block.stop()
    assert n and sent[:n] == ["terminate"] * n
