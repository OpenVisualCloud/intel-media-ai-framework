# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Bench-owned fakes for the self-tests: a fake ``perf`` program and a fake run for the block protocol.

The fake perf speaks perf stat's control protocol (``--control fifo:ctl,ack``: ping, enable, disable answered
"ack"), counts enabled time, and on SIGINT writes one block of totals in perf's ``-x ,`` layout to ``-o``.
FAKE_PERF_MODE: "" (well behaved), "late-enable" (no ack for enable), "no-ping" (never ready), "hang" (ignores
SIGINT), "exit" (exits at once).
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from maif_bench import media, results
from maif_bench.host import HostFacts
from maif_bench.records import Engine, Reading, RunFacts
from maif_bench.stack import DockerApi
from maif_bench.stack import Engine as Target
from maif_tests.clients import Langflow, McpClient

PERF_SCRIPT = textwrap.dedent(
    """\
    import os, select, signal, sys, time
    mode = os.environ.get("FAKE_PERF_MODE", "")
    if mode == "exit":
        sys.exit("fake perf: refused")
    argv = sys.argv[1:]
    out = argv[argv.index("-o") + 1]
    ctl, ack = argv[argv.index("--control") + 1].removeprefix("fifo:").split(",")
    events = argv[argv.index("-e") + 1].split(",")
    cgroups = argv[argv.index("--for-each-cgroup") + 1].split(",") if "--for-each-cgroup" in argv else []
    stop = []
    signal.signal(signal.SIGINT, (lambda *_: None) if mode == "hang" else (lambda *_: stop.append(1)))
    rfd, wfd = os.open(ctl, os.O_RDWR), os.open(ack, os.O_WRONLY)
    with open(out + ".log", "a") as log:
        log.write("started " + " ".join(argv) + "\\n")
    enabled, since = 0.0, None
    while not stop:
        if not select.select([rfd], [], [], 0.05)[0]:
            continue
        for cmd in os.read(rfd, 4096).decode().split():
            with open(out + ".log", "a") as log:
                log.write(cmd + "\\n")
            if cmd == "enable":
                since = time.monotonic()
            if cmd == "disable" and since is not None:
                enabled, since = enabled + time.monotonic() - since, None
            if (mode == "late-enable" and cmd == "enable") or (mode == "no-ping" and cmd == "ping"):
                continue
            os.write(wfd, b"ack\\n")
    ns = int(enabled * 1e9)
    lines = ["# started on a toy host", ""]
    if cgroups:
        lines += [f"{1000 * (i + 1)},,{e},{c},{ns},100.00,," for c in cgroups for i, e in enumerate(events)]
    else:
        lines += [f"S{s},8,{512.0 * (s + 1)},MiB,{e},{2 * ns},100.00,," for s in (0, 1) for e in events]
    with open(out, "w") as f:
        f.write("\\n".join(lines) + "\\n")
    """
)


def fake_perf(directory: Path) -> tuple[str, ...]:
    """Write the fake perf program; the argv prefix to run it with (like ``("perf",)``)."""
    script = directory / "fakeperf.py"
    script.write_text(PERF_SCRIPT, encoding="utf-8")
    return (sys.executable, str(script))


# ------------------------------------------------------------------------------------------- the fake stack


class Engines:
    """Engine counters that advance per request: what the fake MCP servers and Langflow send each engine."""

    NAMES = {"llm": "vllm-llm", "vision": "florence2", "asr": "vllm-whisper", "embed": "vllm-embed",
             "rerank": "vllm-rerank"}  # fmt: skip

    def __init__(self) -> None:
        self.success = dict.fromkeys(self.NAMES.values(), 0.0)

    def bump(self, role: str, n: int = 1) -> None:
        self.success[self.NAMES[role]] += n

    def scrape(self) -> tuple[Engine, ...]:
        return tuple(
            Engine(name, {'vllm:request_success_total{finished_reason="stop"}': v, "vllm:num_requests_running": 0.0,
                          "vllm:num_requests_waiting": 0.0, "vllm:request_decode_time_seconds_sum": 0.5 * v,
                          "vllm:request_prefill_time_seconds_sum": 0.1 * v, "vllm:generation_tokens_total": 9 * v})
            for name, v in sorted(self.success.items())
        )  # fmt: skip


ANSWERS = {
    "T2.1": 'At 1:17 someone says "It\'s not my fault, you know".',
    "T2.2": "The title Tears of Steel appears at 0:05, after a scientist and a brain.",
}


def mcp_servers(engines: Engines, log: list[str], *, evidence_error: bool = False) -> dict[str, MCPServer]:
    """In-process media-curation and video-curation-search with the tools the bench calls."""
    curation, vcs, state = MCPServer("media-curation"), MCPServer("video-curation-search"), {"started": 0.0}

    @curation.tool()
    def start_curation(source_uri: str, source_sha256: str, classification: str, plan: str) -> dict[str, Any]:
        del source_uri, classification, plan
        now = time.monotonic_ns()
        for i, (unit, stage, tool) in enumerate((("frames:0000", "caption", "caption_image"),
                                                 ("speech:0000", "transcribe", "transcribe_audio"),
                                                 ("frames:0000", "index", "index_chunk"))):  # fmt: skip
            line = {"event": "upstream_call", "job": "cur_a", "unit": unit, "stage": stage, "tool": tool,
                    "attempt": 0, "t_start": now + i * 1000, "t_end": now + (i + 1) * 1000, "status": "ok",
                    "args_n": {"images": 2}, "result_n": {"succeeded_count": 2}}  # fmt: skip
            log.append("2026-11-26 curation.calls " + json.dumps(line))
        engines.bump("vision")
        state["started"] = time.time()
        return {"job_id": "cur_a", "status": "queued", "deduplicated": False, "content_id": f"sha256:{source_sha256}"}

    @curation.tool()
    def get_curation_job(job_id: str) -> dict[str, Any]:
        finished = datetime.fromtimestamp(state["started"] + 0.001, UTC).isoformat()
        return {"job_id": job_id, "status": "succeeded", "tenant": "local", "content_id": "x",
                "progress": {"frames": {"done": 1, "total": 1}, "speech": {"done": 1, "total": 1}},
                "counts": {"indexed": 4, "skipped": 0, "failed": 0}, "error_count": 0, "error_kinds": {},
                "created_at": finished, "started_at": finished, "finished_at": finished}  # fmt: skip

    @curation.tool()
    def cancel_curation_job(job_id: str) -> dict[str, Any]:
        return {"job_id": job_id, "cancel_requested": True}

    @vcs.tool()
    def delete_content(content_id: str) -> dict[str, Any]:
        return {"content_id": content_id, "deleted": 0}

    @vcs.tool()
    def get_index_state(content_id: str) -> dict[str, Any]:
        return {"assets": [{"content_id": content_id, "searchable": 4}]}

    @vcs.tool()
    def retrieve_evidence(content_id: str, from_ns: int, to_ns: int, limit: int, offset: int) -> list[dict[str, Any]]:
        del from_ns, to_ns, limit
        if evidence_error:
            raise ToolError("the index is unavailable")
        rows = [("visual", 6, "the title Tears of Steel"), ("speech", 16, "it's not my fault, you know")]
        return [] if offset else [{"content_id": content_id, "modality": m, "start_ns": s * 10**9,
                                   "end_ns": (s + 2) * 10**9, "fused_text": t} for m, s, t in rows]  # fmt: skip

    @vcs.tool()
    def search(query: str, top_n: int) -> dict[str, Any]:
        del query, top_n
        engines.bump("embed")
        engines.bump("rerank")
        return {"chunks": [{"content_id": "x", "start_ns": 6 * 10**9, "end_ns": 8 * 10**9}]}

    mp = MCPServer("mp")

    @mp.tool()
    def detect_objects() -> dict[str, Any]:  # listed only: plan full's precondition
        return {}

    return {"media-curation": curation, "video-curation-search": vcs, "media-processing": mp}


def langflow_server(engines: Engines) -> ThreadingHTTPServer:
    """Langflow: auto_login, the flow list, a streamed run (two LLM spans: the engine moves twice), traces."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802  # pylint: disable=invalid-name
            path = self.path.split("?")[0]
            now = time.time()
            if path == "/api/v1/auto_login":
                self._send({"access_token": "t"})
            elif path == "/api/v1/flows/":
                self._send([{"id": "f1", "name": "Default_Media_Curation_Flow"}])
            elif path == "/api/v1/monitor/traces":
                self._send({"traces": [{"id": "t1"}]})
            else:
                spans = [{"type": "llm", "name": "LLM", "startTime": now - 2, "endTime": now - 1},
                         {"type": "tool", "name": "search", "startTime": now - 1, "endTime": now - 0.5},
                         {"type": "llm", "name": "LLM", "startTime": now - 0.5, "endTime": now - 0.1}]  # fmt: skip
                self._send({"spans": spans})

        def do_POST(self) -> None:  # noqa: N802  # pylint: disable=invalid-name
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = ANSWERS.get(str(body["session_id"]).rsplit("-", 1)[-1], "Nothing at 0:10.")
            engines.bump("llm", 2)
            result = {
                "session_id": body["session_id"],
                "outputs": [{"outputs": [{"results": {"message": {"text": text}}}]}],
            }
            self._send({"event": "end", "data": {"result": result}})

        def do_DELETE(self) -> None:  # noqa: N802  # pylint: disable=invalid-name
            self._send({})

        def log_message(self, format: str, *args: object) -> None:  # pylint: disable=redefined-builtin
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class FakeRun(results.Run):
    """A Run over the fake stack: in-process MCP servers, the fake Langflow, engine counters, empty host readings."""

    fakes: Any = None

    def reading(self, threads: tuple[str, ...] = ()) -> Reading:
        del threads
        return Reading(time.monotonic(), 0.0, time.time(), 100, 0, (), (), (), ())

    def scrape(self) -> tuple[Engine, ...]:
        return self.fakes.engines.scrape()

    def perf(self) -> None:
        return None

    def mcp(self, service: str, timeout_s: float = 600.0) -> McpClient:
        return McpClient(f"http://{service}/mcp", timeout_s=timeout_s, server=self.fakes.servers[service])

    def langflow(self) -> Langflow:
        client = Langflow(self.fakes.langflow, None)
        client.login()
        return client


def make_run(folder: Path, features: dict[str, bool], *, evidence_error: bool = False) -> FakeRun:
    """A run folder and a FakeRun with every engine role, and media patched to a tiny local clip."""
    engines, log = Engines(), []
    lf = langflow_server(engines)

    def docker(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, content="\n".join(log).encode())

    folder.mkdir(parents=True)
    targets = {role: Target(role, name, "http://127.0.0.1:9", "m", 8192) for role, name in Engines.NAMES.items()}
    facts = RunFacts(16, {}, {r: t.container for r, t in targets.items()}, tuple(Engines.NAMES.values()))
    host = HostFacts("toy", "toy", "0x1", "6.8.0-toy", 1, tuple(range(16)), (), (), {}, (), "", None, "", 0, 0)
    config = SimpleNamespace(workspace_inputs=folder, checkout=folder, agent_tenant="local", langflow_api_key=None)
    endpoints, perf = SimpleNamespace(config=config), "absent: perf is not installed"
    run = FakeRun(
        folder.name, folder, endpoints, (), host, facts, targets, features, perf, None,
        docker=DockerApi(httpx.MockTransport(docker)),
    )  # fmt: skip
    run.fakes = type("Fakes", (), {"engines": engines, "langflow": f"http://127.0.0.1:{lf.server_address[1]}",
                                   "servers": mcp_servers(engines, log, evidence_error=evidence_error)})  # fmt: skip
    run.measured = (replace(_container("media-curation"), service="media-curation"),)
    return run


def _container(name: str) -> Any:
    from maif_bench.stack import Container  # pylint: disable=import-outside-toplevel

    return Container(name, "mcp-servers", name, "curation", "id", 1, "", "", "", "", 0, False, (), {})


def fake_media(directory: Path) -> media.Clip:
    """A tiny local clip standing in for the 90 s one (the pins' sha256 is not checked by the fakes)."""
    path = directory / "tos-90s.mp4"
    path.write_bytes(b"not a film")
    return media.Clip("tos-90s.mp4", path, media.clip_sha256(), 90.125)


def install(directory: Path, options: dict[str, Any]) -> None:
    """Patch maif_bench for a pytester subprocess: open_run yields a FakeRun (or refuses), media is local, quiet
    polls without sleeping. ``options``: features, refuse, evidence_error."""
    import maif_bench  # pylint: disable=import-outside-toplevel
    import maif_bench.measure  # noqa: F401  # pylint: disable=import-outside-toplevel,unused-import

    # maif_tests.plugin's workspace fixture (the stack lock) reads this when pytest configures, after this import.
    (directory / "workspace" / "inputs").mkdir(parents=True, exist_ok=True)
    os.environ["MAIF_WORKSPACE_DIR"] = str(directory / "workspace")
    # This subprocess inherits an xdist worker's environment; the benchmarks refuse to run under -n.
    os.environ.pop("PYTEST_XDIST_WORKER", None)

    run = make_run(directory / "run", options["features"], evidence_error=options.get("evidence_error", False))
    clip = fake_media(directory)

    @contextmanager
    def fake_open_run(stack: Any, root: Path, *, restart_stack: bool = False) -> Iterator[Any]:
        del stack, root, restart_stack
        if options.get("refuse"):
            raise results.Refused(options["refuse"])
        yield run

    maif_bench.open_run = fake_open_run  # type: ignore[assignment]
    media.clip = lambda *_, **__: clip  # type: ignore[assignment]
    media.stage = lambda inputs, c, mp: media.Staged(c, c.path)  # type: ignore[assignment]
    media.remove = lambda staged: None  # type: ignore[assignment]
    media.subtitles = lambda *_, **__: SRT  # type: ignore[assignment]
    setattr(sys.modules["maif_bench.measure"], "QUIET_POLL_S", 0.0)


SRT = "1\n00:01:16,000 --> 00:01:18,000\nIt's not my fault, you know.\n"
