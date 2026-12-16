# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The bench's clients (#14 cases/engines.py, clients.py, cases/curate.py and cases/ask.py): streamed completions,
nonce prompts and images, caption, ASR, embed and rerank requests, MCP calls that raise on a tool error, the
call log, the index's moments, Langflow runs and spans, and #14's strict ``answer_text``.
"""

from __future__ import annotations

import base64
import hashlib
import itertools
import json
import math
import secrets
import struct
import time
import wave
import zlib
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx

from maif_bench.quality import load_gold, load_yaml
from maif_bench.stack import Engine, load_contracts
from maif_tests.clients import Langflow, McpClient, http
from maif_tests.expect import ok

REQUEST_TIMEOUT_S = 600.0
TURN_TIMEOUT_S = 900.0
ORDINARY_IDS = (1000, 30000)  # ordinary BPE tokens in every deployed tokenizer
NONCE_TOKENS = 4  # the nonce's digits lead the prompt: unique well within the first KV block
FRAME_CAPTION_TEXT = (
    "Describe what is visible in this image, factually, in one or two sentences. "
    "Describe only what the pixels show. Do not speculate about anything outside the frame, "
    "do not identify individuals, and do not infer intent or emotion."
)
ASR_LANGUAGE, ASR_PIECE_S = "en", 30.0
EVIDENCE_PAGE = 200
SPAN_TRIES, SPAN_WAIT_S = 3, 2.0


@dataclass
class Outcome:
    """One client request as it went: whether the engine accepted it (``reached``) and what came back."""

    sent_s: float
    first_byte_s: float | None = None
    last_byte_s: float | None = None
    prompt_tokens: int = 0
    generation_tokens: int = 0
    finished_reason: str | None = None
    reached: bool = False
    error: str | None = None
    body: Any = None

    @property
    def ok(self) -> bool:
        return self.reached and self.error is None

    def as_json(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if k != "body"} | {"ok": self.ok}


def nonces() -> Iterator[int]:
    """Unique per request and per engine lifetime: a random 48-bit base, then a counter."""
    return itertools.count(secrets.randbits(48) << 12)


def token_prompt(nonce: int, length: int, vocab_size: int = ORDINARY_IDS[1]) -> tuple[int, ...]:
    """``length`` token ids led by the nonce's digits (no prefix-cache hit), then filler."""
    low, span = ORDINARY_IDS[0], vocab_size - ORDINARY_IDS[0]
    digits = [low + (nonce // span**i) % span for i in range(NONCE_TOKENS)]
    filler = [low + (i * 7919) % span for i in range(max(0, length - NONCE_TOKENS))]
    return tuple((digits + filler)[:length])


def _gradient(width: int, height: int) -> bytes:
    red = bytes((x * 255) // max(1, width - 1) for x in range(width))
    return b"".join(
        b"\0" + bytes(v for r in red for v in (r, (y * 255) // max(1, height - 1), y % 256)) for y in range(height)
    )


def nonce_image(nonce: int, width: int = 1280, height: int = 720) -> bytes:
    """A gradient PNG whose first pixels carry the nonce's bytes (no multimodal-cache hit)."""
    raw = bytearray(_gradient(width, height))
    stamp = bytes(b for b in nonce.to_bytes(8, "big") for _ in range(3))
    raw[1 : 1 + min(len(stamp), 3 * width)] = stamp[: 3 * width]

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )


def wav_seconds(data: bytes) -> float:
    with wave.open(BytesIO(data), "rb") as source:
        return source.getnframes() / source.getframerate()


def _sse(lines: Iterator[str]) -> Iterator[dict[str, Any]]:
    for line in lines:
        if line.startswith("data:") and (payload := line[5:].strip()) and payload != "[DONE]":
            yield json.loads(payload)


def complete(target: Engine, prompt: tuple[int, ...], max_tokens: int) -> Outcome:
    """One streamed /v1/completions request of token ids: first and last byte, usage, finish reason."""
    body = {"model": target.model, "prompt": list(prompt), "max_tokens": max_tokens, "temperature": 0,
            "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}  # fmt: skip
    client = http(target.base_url, REQUEST_TIMEOUT_S)  # before the clock: its setup cost is the host's OpenSSL
    out = Outcome(time.monotonic())
    try:
        with client, client.stream("POST", "/v1/completions", json=body) as r:
            if r.status_code != 200:
                out.error = f"HTTP {r.status_code}"
                return out
            out.reached = True
            for chunk in _sse(r.iter_lines()):
                now = time.monotonic()
                for choice in chunk.get("choices") or []:
                    if out.first_byte_s is None and choice.get("text") is not None:
                        out.first_byte_s = now
                    out.finished_reason = choice.get("finish_reason") or out.finished_reason
                usage = chunk.get("usage") or {}
                out.prompt_tokens = int(usage.get("prompt_tokens") or out.prompt_tokens)
                out.generation_tokens = int(usage.get("completion_tokens") or out.generation_tokens)
                out.last_byte_s = now
    except (httpx.HTTPError, ValueError) as error:
        out.error = f"{type(error).__name__}: {error}"[:200]
        out.finished_reason = out.finished_reason or "abort"
    if out.error is None and out.prompt_tokens != len(prompt):
        out.error = f"the engine saw {out.prompt_tokens} prompt tokens, not {len(prompt)}"
    return out


def post(target: Engine, path: str, finished_reason: str | None = None, **kwargs: Any) -> Outcome:
    """One non-streamed request (JSON or multipart); usage read when the engine reports it."""
    client = http(target.base_url, REQUEST_TIMEOUT_S)  # before the clock: its setup cost is the host's OpenSSL
    out = Outcome(time.monotonic())
    try:
        with client:
            response = client.post(path, **kwargs)
        out.first_byte_s = out.last_byte_s = time.monotonic()
        if response.status_code != 200:
            out.error = f"HTTP {response.status_code}"
            return out
        out.reached, out.body = True, response.json()
    except (httpx.HTTPError, ValueError) as error:
        out.error = f"{type(error).__name__}: {error}"[:200]
        return out
    usage = (out.body.get("usage") or {}) if isinstance(out.body, dict) else {}
    out.prompt_tokens = int(usage.get("prompt_tokens") or usage.get("total_tokens") or 0)
    out.generation_tokens = int(usage.get("completion_tokens") or 0)
    choices = out.body.get("choices") if isinstance(out.body, dict) else None
    out.finished_reason = choices[0].get("finish_reason") if choices else finished_reason
    return out


def image_request(target: Engine, text: str, mime: str, data: bytes, **extra: Any) -> Outcome:
    """One chat completion of an instruction and an image; ``extra`` are more body fields (no others are sent)."""
    url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
    content = [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": url}}]
    body = {"model": target.model, "messages": [{"role": "user", "content": content}], **extra}
    return post(target, "/v1/chat/completions", json=body)


def vision_request(target: Engine, nonce: int, png: bytes) -> Outcome:
    return image_request(target, f"[{nonce}] Describe this frame in one sentence.", "image/png", png,
                         max_tokens=128, temperature=0)  # fmt: skip


def caption_request(target: Engine, jpeg: bytes) -> Outcome:
    """The product's caption request: its instruction, then the image (no other parameter)."""
    return image_request(target, FRAME_CAPTION_TEXT, "image/jpeg", jpeg)


def caption_text(out: Outcome) -> str:
    choices = out.body.get("choices") if isinstance(out.body, dict) else None
    return str(((choices or [{}])[0].get("message") or {}).get("content") or "") if out.ok else ""


def transcribe(target: Engine, name: str, data: bytes) -> Outcome:
    form = {"model": target.model, "language": ASR_LANGUAGE, "response_format": "json", "temperature": "0"}
    out = post(target, "/v1/audio/transcriptions", data=form, files={"file": (name, data, "audio/wav")})
    out.finished_reason = None  # Whisper reports no usage: W2 counts requests
    return out


def text_for(nonce: int) -> str:
    return f"{nonce} a person walks along a pale corridor while somebody speaks off screen about the city"


def rerank_body(target: Engine, nonce: int, documents: int = 4) -> dict[str, Any]:
    return {"model": target.model, "query": f"{nonce} who says it is not their fault",
            "documents": [text_for(nonce + i) for i in range(1, documents + 1)]}  # fmt: skip


def call_ok(client: McpClient, tool: str, args: Mapping[str, Any]) -> Any:
    """An MCP call whose tool error raises (#20 ``expect.ok``): #14's calls raised on isError."""
    return ok(client.call(tool, dict(args)))


def audio_pieces(mp: McpClient, workspace: Path, uri: str, sha256: str) -> list[tuple[str, bytes]]:
    """The clip's audio as the product cuts it (extract_audio, 30 s pieces), read from the host's workspace
    (``workspace``: the directory mounted at /workspace) and digest-checked."""
    result = call_ok(mp, "extract_audio", {
        "idempotency_key": f"maif-bench-asr-{sha256[:24]}", "source": {"uri": uri, "expected_sha256": sha256},
        "options": {"stream_index": 0, "piece_duration_ns": int(ASR_PIECE_S * 1e9), "overlap_ns": 0},
    })  # fmt: skip
    pieces = []
    for artifact in (result.get("artifacts") if isinstance(result, dict) else None) or []:  # beside "data"
        if str(artifact.get("media_type", "")).startswith("audio/"):
            data = (workspace / str(artifact["uri"]).split("://", 1)[1]).read_bytes()
            if hashlib.sha256(data).hexdigest() != str(artifact["sha256"]).removeprefix("sha256:"):
                raise AssertionError(f"audio piece {artifact['uri']} differs from its digest")
            pieces.append((str(artifact["uri"]).rsplit("/", 1)[-1], data))
    return pieces


def load_probes() -> tuple[tuple[str, str], ...]:
    return tuple((p, query) for p, (_, _, query) in load_gold().probes.items())


def probe_record(probe: str, result: Any, error: str | None) -> dict[str, Any]:
    """One probe's timed chunks, best first: clip-second intervals and content ids."""
    chunks = (result or {}).get("chunks") if isinstance(result, dict) else None
    timed = [c for c in chunks or [] if isinstance(c.get("start_ns"), int) and isinstance(c.get("end_ns"), int)]
    return {"probe": probe, "hits": [[c["start_ns"] / 1e9, c["end_ns"] / 1e9] for c in timed],
            "content_ids": [str(c.get("content_id") or "") for c in timed], "error": error}  # fmt: skip


def parse_time(value: object) -> float | None:
    """Unix seconds from an ISO string (naive = UTC), Unix seconds or Unix milliseconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) / (1000 if value > 1e11 else 1)
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).timestamp()


def content_id(sha256: str) -> str:
    return f"sha256:{sha256}"


def call_lines(logs: str) -> list[dict[str, Any]]:
    """Every job's ``upstream_call`` lines from media-curation's log, times in monotonic seconds."""
    names, out = load_contracts()["call_log"], []
    for line in logs.splitlines():
        start = line.find("{")
        try:
            item = json.loads(line[start:]) if start >= 0 else None
        except ValueError:
            continue
        if isinstance(item, dict) and item.get("event") == names["event"]:
            t0, t1 = item.get(names["start"]), item.get(names["end"])
            if isinstance(t0, int) and isinstance(t1, int):
                out.append({**item, "start_s": t0 / 1e9, "end_s": t1 / 1e9})
    return sorted(out, key=lambda c: c["start_s"])


def caption_counts(lines: list[dict[str, Any]]) -> tuple[int, int]:
    """(frames sent to captioning, captions returned) of one job's lines; -1 for both without a call log."""
    if not lines:
        return -1, -1
    captions = [line for line in lines if line.get("tool") == "caption_image"]
    sent = sum(int((line.get("args_n") or {}).get("images", 0)) for line in captions if line.get("attempt") == 0)
    returned = sum(int((n := line.get("result_n") or {}).get("succeeded_count", n.get("observations", 0)))
                   for line in captions if line.get("status") == "ok")  # fmt: skip
    return sent, returned


def job_record(job: Mapping[str, Any], submitted_wall: float, sha256: str) -> dict[str, Any]:
    """The curation job as the record keeps it: status, progress, counts, errors, server times."""
    keep = ("job_id", "status", "tenant", "progress", "counts", "error_count", "error_kinds", "content_id")
    times = {k: parse_time(job.get(k)) for k in ("created_at", "started_at", "finished_at")}
    return {k: job.get(k) for k in keep} | {"submitted_wall": submitted_wall, "times": times, "sha256": sha256}


def read_moments(vcs: McpClient, sha256: str, duration_s: float) -> list[dict[str, Any]]:
    """Every moment the index holds for the asset, paged by ``retrieve_evidence`` over the timeline."""
    asset, out = content_id(sha256), []
    for page in range(100):
        rows = call_ok(vcs, "retrieve_evidence", {"content_id": asset, "from_ns": 0, "limit": EVIDENCE_PAGE,
                       "to_ns": math.ceil(duration_s + 1) * 10**9, "offset": page * EVIDENCE_PAGE})  # fmt: skip
        rows = [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []
        out += [{"content_id": str(r.get("content_id") or asset), "start_s": r["start_ns"] / 1e9,
                 "modality": "speech" if r.get("modality") == "speech" else "visual", "end_s": r["end_ns"] / 1e9,
                 "text": str(r.get("fused_text") or "")}
                for r in rows if isinstance(r.get("start_ns"), int) and isinstance(r.get("end_ns"), int)]  # fmt: skip
        if len(rows) < EVIDENCE_PAGE:
            break
    return out


def searchable(vcs: McpClient, sha256: str) -> bool:
    """The product's "indexed and searchable" answer for the asset."""
    state = call_ok(vcs, "get_index_state", {"content_id": content_id(sha256)}) or {}
    assets = state.get("assets") if isinstance(state, dict) else None
    return any((a.get("searchable") or 0) > 0 for a in assets or [] if a.get("content_id") == content_id(sha256))


def answer_text(result: Mapping[str, Any]) -> str:
    """#14's strict rule: the chat output's text from a run result ('' when there is none), as delivered."""
    for outer in result.get("outputs") or []:
        for inner in outer.get("outputs") or []:
            message = (inner.get("results") or {}).get("message") or {}
            if isinstance(message, dict) and message.get("text") is not None:
                return str(message["text"])
    return ""


def _headers(lf: Langflow) -> Mapping[str, str]:
    """#20's login headers (#20 has no public JSON method yet), logged in on first use."""
    if not lf._headers:  # pylint: disable=protected-access
        lf.login()
    return lf._headers  # pylint: disable=protected-access


def _lf_json(lf: Langflow, method: str, path: str, timeout_s: float = 60.0, **kwargs: Any) -> Any:
    """A Langflow JSON call with #20's login headers."""
    with http(lf.url, timeout_s, _headers(lf)) as client:
        response = client.request(method, path, **kwargs)
    response.raise_for_status()
    return response.json() if response.content else None


def find_flow(lf: Langflow, name: str) -> str:
    found = [f for f in _lf_json(lf, "GET", "/api/v1/flows/", params={"get_all": "true", "header_flows": "true"})
             if f.get("name") == name]  # fmt: skip
    if len(found) != 1:
        raise AssertionError(f"{len(found)} Langflow flows are named {name!r}; fix: re-run ./installation.sh")
    return str(found[0]["id"])


def run_flow(lf: Langflow, flow_id: str, message: str, session: str) -> tuple[str, str]:
    """(answer text, run id) of one streamed turn of ``POST /api/v1/run/<flow>`` (#14 Langflow.run)."""
    body = {"input_value": message, "input_type": "chat", "output_type": "chat", "session_id": session}
    result: Mapping[str, Any] = {}
    with http(lf.url, TURN_TIMEOUT_S, _headers(lf)) as client:
        with client.stream("POST", f"/api/v1/run/{flow_id}", params={"stream": "true"}, json=body) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                line = line.strip().removeprefix("data:").strip()
                try:
                    event = json.loads(line) if line else {}
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("event") == "end":
                    result = (event.get("data") or {}).get("result") or {}
                elif event.get("event") == "error":
                    raise RuntimeError(f"Langflow run error: {str(event.get('data'))[:300]}")
                elif "outputs" in event:
                    result = event
    return answer_text(result), str(result.get("session_id") or session)


SPAN_FIELDS = {"type": ("type", "span_type"), "start": ("startTime", "start_time"), "end": ("endTime", "end_time"),
               "latency": ("latencyMs", "latency_ms")}  # fmt: skip


def _field(span: Mapping[str, Any], name: str) -> Any:
    return next((span[key] for key in SPAN_FIELDS[name] if span.get(key) is not None), None)


def flatten_spans(spans: list[Mapping[str, Any]]) -> Iterator[Mapping[str, Any]]:
    for span in spans:
        yield span
        yield from flatten_spans(list(span.get("children") or []))


def to_span_records(trace: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The llm and tool spans of one trace; agent and chain spans are framework time."""
    out = []
    for span in flatten_spans(list(trace.get("spans") or [])):
        kind, start = str(_field(span, "type") or ""), parse_time(_field(span, "start"))
        if kind not in ("llm", "tool") or start is None:
            continue
        end = parse_time(_field(span, "end"))
        if end is None:
            latency = _field(span, "latency")
            end = start + (float(latency) / 1000 if isinstance(latency, (int, float)) else 0.0)
        out.append(
            {"name": str(span.get("name") or kind), "kind": kind, "start_wall": start, "end_wall": max(start, end)}
        )
    return sorted(out, key=lambda s: (s["start_wall"], s["name"]))


def read_spans(lf: Langflow, run_id: str) -> list[dict[str, Any]]:
    """The turn's spans, retried briefly (the last ones can land after the response)."""
    spans: list[dict[str, Any]] = []
    for attempt in range(SPAN_TRIES):
        try:
            listed = _lf_json(lf, "GET", "/api/v1/monitor/traces", params={"session_id": run_id, "size": 50})
            traces = listed.get("traces") if isinstance(listed, dict) else listed
            found = [
                s
                for t in traces or []
                for s in to_span_records(_lf_json(lf, "GET", f"/api/v1/monitor/traces/{t['id']}"))
            ]
            spans = sorted(found, key=lambda s: (s["start_wall"], s["name"]))
        except httpx.HTTPError:
            spans = []
        if any(s["kind"] == "llm" for s in spans) or attempt + 1 == SPAN_TRIES:
            return spans
        time.sleep(SPAN_WAIT_S)
    return spans


def load_questions(path: Path) -> tuple[str, dict[str, str], tuple[dict[str, str], ...]]:
    """(flow name, warm-up turn, questions) of #14's questions.yaml; a turn is ``{"id": ..., "text": ...}``."""
    data = load_yaml(path)
    turn = [{"id": str(q["id"]), "text": str(q["text"])} for q in (data["warmup"], *data["questions"])]
    return str(data["flow"]), turn[0], tuple(turn[1:])
