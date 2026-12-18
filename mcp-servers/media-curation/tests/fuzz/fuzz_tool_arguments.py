# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Target 4: the media-curation MCP tool arguments (threat model AV7, AV15).

Input: byte 0 selects the tool (start_curation, get_curation_job, cancel_curation_job,
list_curation_plans), the rest is JSON (UTF-8) used as the tool's arguments. The server is called
in-process through a FastMCP client, so the SDK's argument validation runs. The job store is a spy
that records what reaches it. A second selector bit makes the store fail with an internal
exception (a psycopg-style error carrying a DSN and SQL), to see what the reply discloses.

Allowed: a refusal (ToolError, MCPError) and non-object JSON. Findings:
- `reply-schema`: a success whose structured content does not validate against the tool's model;
- `store-got-invalid`: a value reached the store outside the documented limits or patterns
  (job id length, tenant, classification, source URI, sha256, model names), i.e. validation was
  bypassed;
- `refused-reached-store`: a call answered with an error after the store had been written to;
- `leak-internal`: an error reply carrying a traceback, DSN, SQL, or exception class name;
- `extra-args-accepted`: a call carrying an undeclared field succeeded and the store saw it;
- `hang`: a call that takes more than a few seconds.
"""

import asyncio
import atexit
import contextlib
import json
import re
from datetime import datetime
from urllib.parse import unquote, urlsplit

import fuzzlib

with fuzzlib.instrument_imports():
    from fastmcp import Client
    from fastmcp.exceptions import ToolError
    from mcp.shared.exceptions import MCPError

    from curation import limits, server
    from curation.contracts import CurationJob, CurationPlans, StartCurationResult


fuzzlib.instrument_all()

TOOLS = ("start_curation", "get_curation_job", "cancel_curation_job", "list_curation_plans")
LEAKS = re.compile(
    r"Traceback|File \"|postgres(ql)?://|password|psycopg|SELECT |INSERT |UPDATE |curation\.job|"
    r"OperationalError|KeyError|AttributeError|TypeError|RuntimeError|InternalFailure|db\.internal|not-a-secret",
    re.I,
)
SHA_RE = re.compile(r"^[0-9a-f]{64}\Z")
TENANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
JOB_ID_RE = re.compile(r"^[^\x00-\x1f\x7f]{1,64}\Z")
MODEL_PROFILE_RE = re.compile(limits.MODEL_PROFILE_NAME_PATTERN.removesuffix("$") + r"\Z")
START_ARGUMENTS = {
    "source_uri",
    "source_sha256",
    "classification",
    "plan",
    "tenant",
    "vision_model",
    "speech_model",
    "embedding_model",
}


def _valid_workspace_uri(uri: str) -> bool:
    if not isinstance(uri, str) or len(uri) > 2048 or not uri.startswith("workspace://inputs/"):
        return False
    if "?" in uri or "#" in uri or any(c == "\\" or ord(c) < 0x20 or ord(c) == 0x7F for c in uri):
        return False
    try:
        parsed = urlsplit(uri)
        segments = [unquote(part, errors="strict") for part in parsed.path.split("/")[1:]]
    except (ValueError, UnicodeDecodeError):
        return False
    return (
        (parsed.scheme, parsed.netloc) == ("workspace", "inputs")
        and parsed.path.startswith("/")
        and bool(segments)
        and not any(
            seg in {"", ".", ".."} or "/" in seg or any(c == "\\" or ord(c) < 0x20 or ord(c) == 0x7F for c in seg)
            for seg in segments
        )
    )


def _has_control_in_json(value: object) -> bool:
    if isinstance(value, str):
        return any(ord(c) < 0x20 or ord(c) == 0x7F for c in value)
    if isinstance(value, dict):
        return any(_has_control_in_json(k) or _has_control_in_json(v) for k, v in value.items())
    if isinstance(value, list):
        return any(_has_control_in_json(item) for item in value)
    return False


def _caller_strings(value: object):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, str):
                yield k
            yield from _caller_strings(v)
    elif isinstance(value, list):
        for item in value:
            yield from _caller_strings(item)


class InternalFailure(Exception):
    pass


class SpyStore:
    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.fail = False
        self.rows: dict[str, dict] = {}

    def reset(self, fail: bool):
        self.calls.clear()
        self.rows.clear()
        self.fail = fail

    def _row(self, job_id, **kw):
        base = {
            "job_id": job_id,
            "status": "queued",
            "cancel_requested": False,
            "tenant": "local",
            "classification": "internal",
            "source_uri": "workspace://inputs/x.mp4",
            "content_id": None,
            "duration_ns": None,
            "plan": {},
            "completed_units": [],
            "totals": {},
            "indexed": 0,
            "skipped": 0,
            "failed": 0,
            "error_count": 0,
            "error_kinds": {},
            "errors": [],
            "warnings": [],
            "fatal_error": None,
            "created_at": datetime(2026, 1, 1),
            "started_at": None,
            "finished_at": None,
            "plan_hash": kw.get("plan_hash", "h"),
        }
        base.update({k: v for k, v in kw.items() if k in base})
        return base

    def _maybe_fail(self):
        if self.fail:
            # Assembled at run time so the source holds no URL with credentials in it (secret scanners flag one).
            credentials = ":".join(("curation", "not-a-secret"))
            raise InternalFailure(
                'connection to server at "db.internal" (10.0.0.5), port 5432 failed: FATAL: password '
                'authentication failed for user "curation"; SELECT * FROM curation.job WHERE job_id = %s; '
                f"dsn=postgresql://{credentials}@db.internal/curation"
            )

    async def create(self, **kw):
        self.calls.append(("create", kw))
        self._maybe_fail()
        row = self._row(f"cur_{len(self.rows)}", **kw)
        self.rows[row["job_id"]] = row
        return row, False

    async def get(self, job_id):
        self.calls.append(("get", {"job_id": job_id}))
        self._maybe_fail()
        return self.rows.get(job_id) or (self._row(job_id) if job_id.startswith("cur_") else None)

    async def cancel(self, job_id):
        self.calls.append(("cancel", {"job_id": job_id}))
        self._maybe_fail()
        row = await self.get(job_id)
        self.calls.pop()
        return row and {**row, "status": "cancelled"}


class NoWorker:
    def wake(self):
        pass


class UnaskedMedia:
    """media-processing, never reached: which tools it offers is unknown, so plans run as given."""

    async def tool_names(self, timeout_s: float) -> frozenset[str] | None:
        del timeout_s
        return None


LOOP = asyncio.new_event_loop()
STORE = SpyStore()
server.store = STORE
server.worker = NoWorker()
server.media = UnaskedMedia()
CLIENT = Client(server.mcp)
_SESSION = contextlib.AsyncExitStack()
LOOP.run_until_complete(_SESSION.enter_async_context(CLIENT))
atexit.register(lambda: LOOP.run_until_complete(_SESSION.aclose()))


def _check_store(_tool: str, args: dict) -> None:
    for kind, kw in STORE.calls:
        if kind == "create":
            if not _valid_workspace_uri(kw["source_uri"]) or not SHA_RE.match(kw["source_sha256"]):
                raise fuzzlib.violation("store-got-invalid", f"source {kw['source_uri']!r} {kw['source_sha256']!r}")
            if kw["classification"] not in limits.CLASSIFICATIONS:
                raise fuzzlib.violation("store-got-invalid", f"classification {kw['classification']!r}")
            if not TENANT_RE.match(kw["tenant"]):
                raise fuzzlib.violation("store-got-invalid", f"tenant {kw['tenant']!r}")
            if _has_control_in_json(kw["plan"]):
                raise fuzzlib.violation("store-got-invalid", "plan with control character reached store")
            _check_models(kw["plan"])
        else:
            job_id = kw["job_id"]
            if not JOB_ID_RE.match(job_id):
                raise fuzzlib.violation("store-got-invalid", f"job_id invalid {job_id!r}")
            if set(args) != {"job_id"}:
                raise fuzzlib.violation("extra-args-accepted", f"{sorted(args)}")


def _check_models(plan: dict) -> None:
    for step in ("caption", "transcript"):
        name = (plan.get(step) or {}).get("model_profile")
        if name is not None and not MODEL_PROFILE_RE.match(name):
            raise fuzzlib.violation("store-got-invalid", f"{step}.model_profile {name!r}")
    embedding = plan.get("embedding_model")
    if embedding is not None and not 1 <= len(embedding) <= limits.MAX_MODEL_ID_LENGTH:
        raise fuzzlib.violation("store-got-invalid", f"embedding_model of {len(embedding)} characters")


def _call(tool: str, args: dict, data: bytes) -> tuple[object | None, str]:
    """The tool's reply, and its text when it is an error (empty for a success)."""
    try:
        result = LOOP.run_until_complete(asyncio.wait_for(CLIENT.call_tool(tool, args, raise_on_error=False), 5))
    except (ToolError, MCPError) as exc:
        return None, str(exc)
    except TimeoutError:
        raise fuzzlib.violation("hang", f"{tool} {data[1:100]!r}") from None
    if result.is_error:
        return None, " ".join(getattr(c, "text", "") for c in result.content)
    return result, ""


def _check_success(tool: str, args: dict, result, fail: bool) -> None:
    content = result.structured_content or {}
    model = {"start_curation": StartCurationResult, "list_curation_plans": CurationPlans}.get(tool, CurationJob)
    try:
        model.model_validate(content)
    except ValueError as exc:
        raise fuzzlib.violation("reply-schema", str(exc)[:200]) from None
    if tool != "list_curation_plans" and fail:
        raise fuzzlib.violation("fail-swallowed", "store failed but call succeeded")
    _check_store(tool, args)
    if tool == "start_curation" and set(args) - START_ARGUMENTS:
        raise fuzzlib.violation("extra-args-accepted", f"{sorted(args)}")
    if tool == "list_curation_plans" and args:
        raise fuzzlib.violation("extra-args-accepted", f"{sorted(args)}")


def _check_refusal(tool: str, args: dict, text: str, fail: bool) -> None:
    lookups_only = tool != "start_curation" and all(c[0] != "create" for c in STORE.calls)
    if STORE.calls and not fail and not lookups_only:
        raise fuzzlib.violation("refused-reached-store", f"{tool} {STORE.calls[:1]}")
    # Blank caller-supplied strings (keys and job_id) so intentional echoes (e.g. extra key names or
    # `no curation job <job_id>`) do not look like server internals.
    scrubbed = text
    for caller in sorted(set(_caller_strings(args)), key=len, reverse=True):
        if len(caller) >= 3:
            scrubbed = scrubbed.replace(caller, "")
    leak = LEAKS.search(scrubbed)
    if leak:
        key = "leak-store-error" if fail else "leak-internal"
        raise fuzzlib.violation(key, f"{leak.group(0)!r} in {text[:200]!r}")
    if "pydantic" in scrubbed.lower() or "validation error for" in scrubbed.lower():
        raise fuzzlib.violation("leak-validation-detail", text[:200])
    _check_store(tool, args)


def test_one_input(data: bytes) -> None:
    if len(data) < 2:
        return
    tool = TOOLS[data[0] & 3]
    fail = bool(data[0] & 4)
    try:
        args = json.loads(data[1:].decode("utf-8", "replace"))
    except (ValueError, RecursionError):
        return
    if not isinstance(args, dict):
        return
    STORE.reset(fail)
    result, text = _call(tool, args, data)
    if result is not None:
        _check_success(tool, args, result, fail)
    else:
        _check_refusal(tool, args, text, fail)


if __name__ == "__main__":
    fuzzlib.main(test_one_input, allowed=())
