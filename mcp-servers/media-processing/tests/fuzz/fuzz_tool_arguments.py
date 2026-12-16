# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Target 4: the media-processing tools' arguments, through the in-process MCP client.

The server is the real `create_server` with the real workspace resolver, artifact store and idempotency
repository. Only the native layer is faked: the discoverer, the four media adapters and the hosted
inference gateway are spies that record a call and fail it with a registered code, so a call that gets
past argument validation is *recorded* rather than executed. Calls go through `mcp.client.Client`, so
the SDK's own argument validation runs first.

Input: the first byte picks a tool from the server's list, the rest is JSON arguments. Before parsing,
`@WS`, `@SHA`, `@AUDIO_URI`, `@AUDIO_SHA`, `@F1_URI`, `@F1_SHA`, `@F2_URI` and `@F2_SHA` are replaced
with the workspace identifier and the digests/URIs of the fixtures, so seeds can be valid.

Allowed: nothing. Findings: an exception from the client call; a hang; a reply that is neither a
success matching the tool's output schema nor a structured error; a Python traceback, exception class
name, host path or raw internal message in any reply; a rejected call that reached a spy.
"""

import asyncio
import concurrent.futures
import json
import logging
import re
import shutil
import tempfile
import threading
import traceback
import wave
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath

import fuzzlib

with fuzzlib.instrument_imports():
    import anyio
    import httpx2
    from jsonschema import Draft202012Validator
    from mcp.client import Client

    from media_mcp.artifacts.provenance import ArtifactOrigin
    from media_mcp.artifacts.workspace import ArtifactPublication, WorkspaceArtifactStore
    from media_mcp.contracts.artifact import SourceTimeRange
    from media_mcp.contracts.common import SourceIdentity
    from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
    from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
    from media_mcp.inference.client import HttpInferenceClient
    from media_mcp.inference.endpoint import InferenceEndpoint
    from media_mcp.mcp.server import InferenceDependencies, MediaAdapters, create_server
    from media_mcp.pipelines.audio import AudioExtractionError
    from media_mcp.pipelines.caption_image import CaptionDependencies
    from media_mcp.pipelines.chunk import VideoChunkingError
    from media_mcp.pipelines.clip import VideoClipError
    from media_mcp.pipelines.discover import DiscoveredAudioStream, DiscoveredMedia, DiscoveredVideoStream
    from media_mcp.pipelines.frames import FrameSamplingError
    from media_mcp.pipelines.transcribe_audio import TranscriptionDependencies
    from media_mcp.sources.workspace import WorkspaceSourceResolver


fuzzlib.instrument_all()

PROTOCOL_VERSION = "2026-07-28"
CALL_TIMEOUT_SECONDS = 30
_SOURCE_BYTES = b"controlled media"


class _Reached:
    """How many times anything below the argument validation ran."""

    count = 0
    log: list[str] = []

    @classmethod
    def hit(cls, what: str) -> None:
        cls.count += 1
        cls.log.append(what)


class _Discoverer:
    async def discover(self, source_path, timeout_seconds):
        _Reached.hit("discover")
        return DiscoveredMedia(
            container="video/quicktime, variant=iso",
            duration_ns=2_000_000_000,
            seekable=True,
            video_streams=(
                DiscoveredVideoStream(
                    index=0,
                    codec="video/x-h264",
                    width=320,
                    height=240,
                    frame_rate_numerator=30,
                    frame_rate_denominator=1,
                    pixel_aspect_ratio_numerator=1,
                    pixel_aspect_ratio_denominator=1,
                ),
            ),
            audio_streams=(
                DiscoveredAudioStream(index=0, codec="audio/mpeg, mpegversion=4", channels=2, sample_rate_hz=48_000),
            ),
        )


def _spy(name: str, error):
    class Spy:
        async def extract(self, *a, **k):
            _Reached.hit(name)
            raise error("MEDIA_CORRUPT", "spy")

        sample = clip = chunk = extract

    return Spy()


def _handle(request):
    _Reached.hit("gateway")
    return httpx2.Response(503, json={"error": "down"})


def _open_client(endpoint):
    return HttpInferenceClient(endpoint, transport=httpx2.MockTransport(_handle))


def _wav() -> bytes:
    buffer = BytesIO()
    # The writer class itself rather than `wave.open(..., "wb")`, whose return type pylint infers as a reader.
    with wave.Wave_write(buffer) as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        wav.writeframes(b"\x00" * 320)
    return buffer.getvalue()


async def _publish(store, context, relative, payload, media_type, tool, start_ns, name):
    source = SourceIdentity(
        uri="workspace://inputs/clip.mp4", source_id="sha256:" + "c2" * 32, sha256="c2" * 32, size_bytes=48_221_904
    )
    async with store.stage(context) as staged:
        staged.path.write_bytes(payload)
        (stored,) = await store.finalize_many(
            context,
            (
                ArtifactPublication(
                    staged=staged,
                    relative_path=PurePosixPath(*relative),
                    origin=ArtifactOrigin(
                        artifact_id=name,
                        media_type=media_type,
                        source_range=SourceTimeRange(start_ns=start_ns, end_ns=start_ns + 10_000_000),
                        source=source,
                        tool_contract=tool,
                    ),
                ),
            ),
        )
    return stored.uri, f"sha256:{stored.sha256}"


class _World:
    def __init__(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="fuzzws-"))
        workspace = self.root / "workspace"
        (workspace / "inputs").mkdir(parents=True)
        (workspace / "inputs" / "clip.mp4").write_bytes(_SOURCE_BYTES)
        (workspace / "inputs" / "other.mp4").write_bytes(b"x")
        self.digest = sha256(_SOURCE_BYTES).hexdigest()
        self.context = LocalExecutionContextProvider().provision(
            VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace
        )
        store = WorkspaceArtifactStore()
        self.subst: dict[bytes, bytes] = {
            b"@WS": self.context.workspace_handle.workspace_id.encode(),
            b"@SHA": self.digest.encode(),
        }
        audio = anyio.run(
            _publish,
            store,
            self.context,
            ("audio", "audio-1.wav"),
            _wav(),
            "audio/wav",
            "extract_audio@0.1.0",
            38_000_000_000,
            "audio-1",
        )
        f1 = anyio.run(
            _publish,
            store,
            self.context,
            ("frames", "af_frame_0001.jpg"),
            b"\xff\xd8\xff-frame1",
            "image/jpeg",
            "sample_frames@0.1.0",
            42_033_333_333,
            "af_frame_0001",
        )
        f2 = anyio.run(
            _publish,
            store,
            self.context,
            ("frames", "af_frame_0002.jpg"),
            b"\xff\xd8\xff-frame2",
            "image/jpeg",
            "sample_frames@0.1.0",
            42_533_333_333,
            "af_frame_0002",
        )
        for key, (uri, digest) in (("AUDIO", audio), ("F1", f1), ("F2", f2)):
            self.subst[f"@{key}_URI".encode()] = uri.encode()
            self.subst[f"@{key}_SHA".encode()] = digest.encode()
        endpoint = InferenceEndpoint(
            base_url="https://gateway.invalid/v1",
            api_key="not-a-secret",
            vision_model="a-vision-model",
            transcribe_model="a-speech-model",
            timeout_seconds=60.0,
        )
        (self.root / "staging").mkdir(mode=0o700, exist_ok=True)
        self.idempotency = InMemoryIdempotencyRepository()
        self.server = create_server(
            execution_context=self.context,
            source_resolver=WorkspaceSourceResolver(
                max_source_bytes=1024,
                staging_root=self.root / "staging",
            ),
            media_discoverer=_Discoverer(),
            artifact_store=store,
            idempotency_repository=self.idempotency,
            media_adapters=MediaAdapters(
                audio_extractor=_spy("extract_audio", AudioExtractionError),
                frame_sampler=_spy("sample_frames", FrameSamplingError),
                video_clipper=_spy("clip_video", VideoClipError),
                video_chunker=_spy("chunk_video", VideoChunkingError),
            ),
            inference=InferenceDependencies(
                transcription=TranscriptionDependencies(endpoint=endpoint, open_client=_open_client),
                caption=CaptionDependencies(endpoint=endpoint, open_client=_open_client),
            ),
        )
        self.loop: asyncio.AbstractEventLoop | None = None
        self.client = None
        self.tools: list = []
        self.validators: dict[str, Draft202012Validator] = {}
        ready = threading.Event()
        threading.Thread(target=lambda: anyio.run(self._serve, ready), daemon=True).start()
        ready.wait()
        for tool in self.tools:
            if tool.output_schema:
                self.validators[tool.name] = Draft202012Validator(tool.output_schema)

    async def _serve(self, ready: threading.Event) -> None:
        async with Client(self.server, mode=PROTOCOL_VERSION) as client:
            self.client = client
            self.tools = sorted((await client.list_tools()).tools, key=lambda t: t.name)
            self.loop = asyncio.get_running_loop()
            ready.set()
            await asyncio.Event().wait()

    def reset_idempotency(self) -> None:
        self.idempotency._entries.clear()  # pylint: disable=protected-access
        self.idempotency._terminal.clear()  # pylint: disable=protected-access

    def call(self, name: str, arguments):
        if self.client is None or self.loop is None:
            raise RuntimeError("the client is started when the module is imported")
        future = asyncio.run_coroutine_threadsafe(self.client.call_tool(name, arguments), self.loop)
        try:
            return future.result(CALL_TIMEOUT_SECONDS)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise fuzzlib.violation("hang", f"{name} did not answer in {CALL_TIMEOUT_SECONDS}s") from None


class _Captured(logging.Handler):
    """Exceptions the SDK logged while it turned a handler failure into an opaque reply."""

    records: list[BaseException] = []

    def emit(self, record):
        if record.exc_info and record.exc_info[1] is not None:
            exc: BaseException = record.exc_info[1]
            while True:
                inner = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
                if inner is None:
                    break
                exc = inner
            self.records.append(exc)


_captured = _Captured()
logging.getLogger().addHandler(_captured)
logging.getLogger().setLevel(logging.ERROR)
logging.disable(logging.NOTSET)
_world = _World()
_FORBIDDEN = (
    re.compile(r"Traceback \(most recent call last\)"),
    re.compile(r'File "[^"]+", line \d+'),
    re.compile(r"\b(?:[A-Za-z_]+\.)*[A-Za-z_]*(?:Error|Exception)\b"),
    re.compile(r"\bpydantic|validation error for|\bpython\b|\.py\b", re.I),
    re.compile(r"/tmp/|/home/|/proc/|/etc/|/usr/|/var/|fuzzws-"),
)


def _texts(result) -> str:
    parts = [getattr(block, "text", "") or "" for block in result.content]
    if result.structured_content is not None:
        parts.append(json.dumps(result.structured_content))
    return "\n".join(parts)


def _escaped_from(records: list) -> str:
    """Where the last exception the SDK swallowed was raised, as `Type@file:line` in the service."""
    if not records:
        return "?"
    exc = records[-1]
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if "/src/media_mcp" in f.filename]
    if not frames:
        return type(exc).__name__
    return f"{type(exc).__name__}@{Path(frames[-1].filename).name}:{frames[-1].lineno}"


def _check_unstructured_error(tool, text: str, raw: str, reached: int) -> None:
    """The SDK's own two shapes: a pydantic argument-validation message, and an opaque reply for an
    exception that escaped the handler. Both are classified once, and reported separately."""
    if reached:
        raise fuzzlib.violation("rejected-call-reached-pipeline", f"{_Reached.log} {text[:300]}")
    if str(_world.root) in text or "Traceback" in text:
        raise fuzzlib.violation("host-path-or-traceback-in-unstructured-error", text[:400])
    if re.fullmatch(r"Error executing tool \w+", text):
        where = _escaped_from(_captured.records)
        raise fuzzlib.violation(f"handler-exception:{tool.name}:{where}", f"{text} {raw[:300]!r}")
    if re.search(r"validation errors? for", text):
        raise fuzzlib.violation("sdk-validation-text-is-not-a-structured-error", text[:300])
    raise fuzzlib.violation(f"unstructured-error:{tool.name}", text[:300])


def _check_no_leak(tool, text: str, raw: str) -> None:
    for pattern in _FORBIDDEN:
        for match in pattern.finditer(text):
            if match.group(0) not in raw:  # what the caller wrote may be echoed
                raise fuzzlib.violation(
                    f"leak:{pattern.pattern[:24]}:{tool.name}", f"{match.group(0)!r} in {text[:400]!r}"
                )
    if str(_world.root) in text:
        raise fuzzlib.violation("host-path", text[:400])


def _check_structured(tool, result, structured, text: str) -> None:
    if structured is None:
        raise fuzzlib.violation("success-without-structured-content", text[:300])
    validator = _world.validators.get(tool.name)
    if validator is not None:
        errors = list(validator.iter_errors(structured))
        if errors:
            raise fuzzlib.violation(
                f"output-schema:{tool.name}", f"{errors[0].message[:200]} :: {json.dumps(structured)[:300]}"
            )
    status = structured.get("status")
    if status is not None and result.is_error != (status in {"error", "cancelled"}):
        raise fuzzlib.violation("is-error-status-mismatch", f"{status} {result.is_error}")
    error = structured.get("error")
    if status == "error" and (not isinstance(error, dict) or not error.get("code")):
        raise fuzzlib.violation("error-without-code", json.dumps(structured)[:300])


def _arguments(body: bytes) -> dict | None:
    for token, value in _world.subst.items():
        body = body.replace(token, value)
    try:
        arguments = json.loads(body.decode("utf-8", errors="replace"))
    except (ValueError, RecursionError):
        return None
    return arguments if isinstance(arguments, dict) else None


def test_one_input(data: bytes) -> None:
    if not data:
        return
    tool = _world.tools[data[0] % len(_world.tools)]
    arguments = _arguments(data[1:])
    if arguments is None:
        return
    _world.reset_idempotency()
    before = _Reached.count
    _Reached.log.clear()
    _captured.records.clear()
    result = _world.call(tool.name, arguments)  # an exception here is a finding on its own
    reached = _Reached.count - before

    text = _texts(result)
    raw = data[1:].decode("utf-8", errors="replace")
    structured = result.structured_content
    if structured is None and result.is_error:
        _check_unstructured_error(tool, text, raw, reached)
    _check_no_leak(tool, text, raw)
    _check_structured(tool, result, structured, text)


if __name__ == "__main__":
    try:
        fuzzlib.main(test_one_input)
    finally:
        shutil.rmtree(_world.root, ignore_errors=True)
