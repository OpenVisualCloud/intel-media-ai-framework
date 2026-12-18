# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The curation MCP server: one call curates a video into the search index as a background job.

The calling agent starts a job and follows it by id. The job calls media-processing to derive the
video's content and search's index_chunk to index it, so no derived result passes through the model
and the agent's work stays the same whatever the video's length.
"""

import logging
import socket
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import psycopg
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError, ValidationError
from fastmcp.server.middleware import Middleware, MiddlewareContext
from mcp.types import CallToolRequestParams, ToolAnnotations
from psycopg_pool import AsyncConnectionPool
from pydantic import ValidationError as PydanticValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse

from . import config
from . import plan as plans
from .contracts import (
    ClassificationArg,
    CurationJob,
    CurationPlans,
    EmbeddingModelArg,
    JobIdArg,
    PlanArg,
    SourceSha256Arg,
    SourceUriArg,
    SpeechModelArg,
    StartCurationResult,
    TenantArg,
    VisionModelArg,
)
from .jobs import JobStore, apply_schema, public_view
from .upstream import McpToolCaller
from .worker import Worker

logger = logging.getLogger(__name__)

_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)
_STARTS_WORK = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=True)
_STOPS_WORK = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)


async def _configure(conn: psycopg.AsyncConnection) -> None:
    await conn.execute(
        "SELECT set_config('statement_timeout', %s, false)",
        (str(round(config.PG_STATEMENT_TIMEOUT_S * 1000)),),
    )
    await conn.commit()


pool = AsyncConnectionPool(
    conninfo=config.pg_dsn(),
    min_size=config.PG_POOL_MIN_SIZE,
    max_size=config.PG_POOL_MAX_SIZE,
    configure=_configure,
    open=False,
    kwargs={"autocommit": True},
)
store = JobStore(pool, config.MAX_RECORDED_ERRORS)
media = McpToolCaller(config.MEDIA_MCP_URL)
worker = Worker(
    store,
    media,
    McpToolCaller(config.SEARCH_MCP_URL),
    concurrency=config.MAX_CONCURRENT_JOBS,
    poll_interval_s=config.POLL_INTERVAL_S,
    lease_s=config.LEASE_S,
    index_timeout_s=config.INDEX_CALL_TIMEOUT_S,
)


class _ConciseArgumentErrors(Middleware):
    """Report a bad argument as its field and the reason, as the SDK's own summary log already does.

    FastMCP's message is pydantic's `str(error)`, which echoes every rejected value back
    (`input_value=...`, so a long or hostile one in full) and links to errors.pydantic.dev with the
    library's version. The field and the reason are what the caller needs to fix the call.
    """

    async def on_call_tool(self, context: MiddlewareContext[CallToolRequestParams], call_next):
        try:
            return await call_next(context)
        except ValidationError as exc:
            cause = exc.__cause__
            if not isinstance(cause, PydanticValidationError):
                raise
            details = cause.errors(include_url=False, include_context=False, include_input=False)
            shown = []
            for d in details[:10]:
                loc = ".".join(str(part) for part in d["loc"])[:80]
                shown.append(f"{loc}: {d['msg']}" if loc else d["msg"])
            more = len(details) - 10
            reasons = "; ".join(shown) + (f"; ... (+{more} more)" if more > 0 else "")
            raise ValidationError(f"invalid arguments for {context.message.name}: {reasons}") from None


# Masked: an exception the code did not raise for the caller (a database or library error) is reported
# by tool name only, since its text can name hosts, tables or values. A ToolError still reaches the caller
# as written, and an argument validation error as its field and reason (_ConciseArgumentErrors).
mcp = FastMCP("media-curation", mask_error_details=True, middleware=[_ConciseArgumentErrors()])


@mcp.tool(title="Curate a video into the search index", annotations=_STARTS_WORK)
async def start_curation(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    source_uri: SourceUriArg,
    source_sha256: SourceSha256Arg,
    classification: ClassificationArg,
    plan: PlanArg,
    tenant: TenantArg = None,
    vision_model: VisionModelArg = None,
    speech_model: SpeechModelArg = None,
    embedding_model: EmbeddingModelArg = None,
) -> StartCurationResult:
    """Start curating a video: sample its frames, detect and caption, transcribe its speech, and
    index the results so search can find them. Returns at once with a job_id; the job runs in the
    background for minutes on a long video. Follow it with get_curation_job, then use search.

    Search first: if search or get_index_state already finds the video, it does not need curating
    again. Starting the same video with the same plan while that job is still running returns the
    running job instead of a second one.

    vision_model and speech_model choose media-processing's captioning and speech models by name,
    and embedding_model is a check that the tenant embeds with the model you expect; each applies on
    top of a preset as well as a plan object.

    A step media-processing cannot run now is skipped and listed in warnings: without an object
    detection model, frames-full and full caption whole frames, with no object detection.
    """
    try:
        resolved = plans.with_models(
            plans.resolve(plan),
            vision_model=vision_model,
            speech_model=speech_model,
            embedding_model=embedding_model,
        )
        # Checked again when the job starts; here so the caller learns it now, and a plan with
        # nothing it can run is refused before a job exists.
        warnings: list[str] = []
        if resolved.detect is not None:
            _, warnings = plans.without_unavailable_steps(resolved, await media.tool_names(config.TOOL_LIST_TIMEOUT_S))
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    row, deduplicated = await store.create(
        tenant=tenant or config.DEFAULT_TENANT,
        classification=classification,
        source_uri=source_uri,
        source_sha256=source_sha256,
        plan=resolved.model_dump(mode="json"),
        plan_hash=resolved.digest(),
    )
    worker.wake()
    return StartCurationResult(
        job_id=row["job_id"],
        status=row["status"],
        deduplicated=deduplicated,
        plan_hash=row["plan_hash"],
        warnings=warnings,
    )


@mcp.tool(title="Check a curation job", annotations=_READ_ONLY)
async def get_curation_job(job_id: JobIdArg) -> CurationJob:
    """Report a curation job's status, progress per stage, how many moments were indexed, skipped
    and failed, and the first failures. Poll it every minute or so until the status is succeeded,
    partial, failed or cancelled."""
    row = await store.get(job_id)
    if row is None:
        raise ToolError(f"no curation job {job_id!r}")
    return CurationJob.model_validate(public_view(row))


@mcp.tool(title="Cancel a curation job", annotations=_STOPS_WORK)
async def cancel_curation_job(job_id: JobIdArg) -> CurationJob:
    """Stop a curation job. A queued job is cancelled at once; a running one stops before its next
    part. Moments it already indexed stay searchable; search's delete_content with this job_id
    removes them."""
    row = await store.cancel(job_id)
    if row is None:
        raise ToolError(f"no curation job {job_id!r}")
    return CurationJob.model_validate(public_view(row))


@mcp.tool(title="List curation plan presets", annotations=_READ_ONLY)
async def list_curation_plans() -> CurationPlans:
    """List the named plans start_curation accepts and the steps each runs."""
    return CurationPlans.model_validate(
        {
            "presets": [
                {"name": name, "description": plans.PRESET_DESCRIPTIONS[name], "plan": preset.model_dump(mode="json")}
                for name, preset in plans.PRESETS.items()
            ]
        }
    )


@mcp.custom_route("/health", methods=["GET"])
async def health_check(_request: Request) -> JSONResponse:
    try:
        async with pool.connection(timeout=3) as conn:
            await conn.execute("SELECT 1")
    # Reported, not raised, and without the driver's text, which names the host, port, user and database.
    except Exception:  # pylint: disable=broad-exception-caught
        logger.warning("health check: database unreachable", exc_info=True)
        return JSONResponse({"status": "unhealthy", "reason": "database unreachable"}, status_code=503)
    return JSONResponse({"status": "ok"})


app = mcp.http_app(
    path="/mcp",
    stateless_http=True,
    json_response=True,
    # Every route, /health included (config.HTTP_ALLOWED_HOSTS says what is answered).
    host_origin_protection=True,
    allowed_hosts=[socket.gethostname(), *config.HTTP_ALLOWED_HOSTS],
    allowed_origins=list(config.HTTP_ALLOWED_ORIGINS),
)
_mcp_lifespan = app.router.lifespan_context


@asynccontextmanager
async def _app_lifespan(asgi_app: Starlette) -> AsyncGenerator[None, None]:
    await pool.open(wait=True)
    try:
        async with pool.connection() as conn:
            outcome = await apply_schema(conn)
        logger.info("curation schema %s", outcome)
        worker.start()
        try:
            async with _mcp_lifespan(asgi_app):
                yield
        finally:
            await worker.stop()
    finally:
        await pool.close()


app.router.lifespan_context = _app_lifespan
