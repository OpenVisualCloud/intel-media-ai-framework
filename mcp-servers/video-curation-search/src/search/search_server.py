# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Video Curation MCP Server: retrieval over indexed video/audio, plus the write path that fills that
index.

MCP is the only interface. Every capability is a tool; the sole HTTP route is /health, which the
deployment's readiness probe calls. Each capability has exactly one entry point - a tool -
rather than a tool plus a parallel REST handler.

The advertised argument and result contracts live in contracts.py; every tool annotates its
parameters and its return type from there, so the schema a calling model reads names its fields and
their units rather than publishing a bare object.

Nine tools, deliberately fewer than the capabilities behind them. Reranking is not a tool: search
retrieves a pool wider than top_n, reranks it and returns top_n, because a cross-encoder can only
improve an order over candidates it was shown and shipping that pool out to a separate tool and back
would cost the caller context for candidates it never keeps. Time-window lookup is not a tool either:
it is retrieve_evidence addressed by from_ns/to_ns instead of by chunk_id.

This server does not orchestrate ingestion. It holds no client for any other MCP server and never
calls one: sampling frames, captioning, detecting objects and transcribing audio are the calling
agent's own tool calls against whatever server provides them, and index_chunk takes the results. So
the agent decides what to derive and how finely to sample, and can see and reason over every
intermediate result. The cost of that visibility is round trips: deriving one asset means many calls,
which is why index_chunk takes a list of moments instead of one.

Nothing writes to the index unless the agent calls index_chunk - no background worker, no implicit
ingest. INSTRUCTIONS below is what actually enforces this for the agent; this note is for maintainers.
Nothing leaves the index unless the agent calls delete_content or clear_index.

Models are chosen per tenant and per search, never per moment. A tenant's embedding model is stored
(profiles.py) and selected only while its index is empty, since vectors of two models are not
comparable; every embedding call resolves it first. The reranker is a per-search argument.
"""

# One module per server: every tool, its instructions and its health route live together, as the MCP
# tool descriptions are read side by side.
# pylint: disable=too-many-lines

import asyncio
import hashlib
import logging
import socket
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from typing import Any, cast

import psycopg
from fastmcp import FastMCP
from fastmcp.exceptions import FastMCPError, ToolError, ValidationError
from fastmcp.server.middleware import Middleware
from mcp.types import ToolAnnotations
from pydantic import ValidationError as PydanticValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse

from . import config, db, profiles, wire
from . import schema_writer as sw
from .contracts import (
    EMBEDDING_MODEL_MISMATCH,
    MAX_INDEX_STATE_ASSETS,
    AllowedClassificationsArg,
    BundlesArg,
    ClearIndexResult,
    ClearJobIdArg,
    ClearTenantArg,
    ConfirmTenantArg,
    ContentIdArg,
    DeleteContentResult,
    DeleteJobIdArg,
    DeleteSourceTypeArg,
    EmbeddingModelSelection,
    EmbedJobIdArg,
    EmbedTextArg,
    Evidence,
    EvidenceChunkIdArg,
    FromNsArg,
    IncludeVectorArg,
    IndexChunkResult,
    IndexClassificationArg,
    IndexModelIdArg,
    IndexState,
    IndexStateContentIdArg,
    IndexStateJobIdArg,
    JobIdArg,
    OptionalChunkIdArg,
    QueryArg,
    ReadJobIdArg,
    ReindexJobIdArg,
    ReindexLimitArg,
    ReindexModelArg,
    ReindexResult,
    SearchContentIdArg,
    SearchFromNsArg,
    SearchModelIdArg,
    SearchResult,
    SearchToNsArg,
    SelectEmbeddingModelIdArg,
    SelectJobIdArg,
    SourceTypeArg,
    StrategyArg,
    TenantArg,
    TextEmbedding,
    ToNsArg,
    TopNArg,
    WindowLimitArg,
    WindowOffsetArg,
)
from .delete import clear_tenant
from .delete import delete_content as _delete_content
from .embeddings import (
    generate_embedding,
    generate_embedding_reporting_truncation,
    generate_embeddings_batched,
)
from .errors import BudgetExceeded, InvalidRequest
from .fuse import BundleRejected, FusionSkipped, fuse_prepared, prepare_bundle
from .ingest import ingest_chunk
from .reindex import queue_reindex
from .retrieve import DEFAULT_WINDOW_LIMIT, resolve_moment, resolve_range
from .search import get_index_state as _get_index_state
from .search import (
    job_assets,
    job_summary,
    new_trace,
    rank_candidates,
    retrieve_candidates,
    tenant_moment_count,
)
from .trace import RecordNotWritten, log_read, log_search

logger = logging.getLogger(__name__)

# The only place the shape of the toolset can be stated: a per-tool description cannot say that
# retrieval comes before derivation, or that identifiers are copied rather than composed.
INSTRUCTIONS = """\
Search over indexed video and audio, and the index behind it. This server holds short, time-ranged
moments ("chunks") cut from ingested media - one per sampled video frame, per detected video event, or
per audio transcript segment - each represented by its own text plus an embedding, so a text query
finds a moment: captions and detected labels for a visual moment, the spoken words for a transcript
segment. No tool here returns media bytes: you get text, time ranges, artifact references and URIs.

Checking and searching are free; deriving is not. get_index_state and search read this server's own
store. Deriving - sampling frames, captioning, detecting objects, transcribing audio - runs real
models over the source, and is the most expensive thing you can do here. Reach for it only once
search and get_index_state together show nothing is indexed for the asset; never to re-confirm
content you've already found, and never for an asset get_index_state already reports as indexed.

Indexing is the only way derived work outlives this turn. There is no background worker and no
implicit ingest: caption or transcribe something and never call index_chunk, and that work is
discarded the moment you answer - the next identical question pays the same cost again. If you derive,
index_chunk before you answer, and pass every moment you derived in one call.

delete_content is the only way anything leaves the index, and it is permanent for every caller. Call
it only when you were asked to remove content, retire a superseded transcription, or reclassify an
asset; never to tidy up or to refresh moments, which indexing them again already does.

Canonical read flow: search -> retrieve_evidence once per moment you intend to quote, cite or show.
Search already reranks its own results, so there is nothing to reorder afterwards. Search results
deliberately do not inline a moment's source URI, artifact references, detections or individual
caption/transcript lines; retrieve_evidence is the only tool that resolves those, addressed either by
one chunk_id (with that detail) or by a from_ns/to_ns window (a time-ordered list without it). To
narrow a list of candidates you already hold, filter it yourself - every field you would filter on is
already in front of you.

Results carry what you can act on and nothing more. There are no relevance percentages to report:
the returned order is the ranking. rerank_score and retrieval_score are each meaningful only against
the others in the same response - never as a match quality shown to a user. Describe a moment from
its caption text, and cite it by its timecode and source URI.

An empty search result is not proof the content is absent. A moment is findable only through the text
recorded for it, and for a frame or event moment that text is one or two factual caption sentences
plus detected object labels - never anything that was merely said. Speech is indexed separately, one
moment per transcript segment, so a question about what someone said needs a search with
source_type="transcript_segment" before you conclude it is not there. Something visible but neither
described nor detected was never indexed as text. So when a search over an asset that get_index_state
reports as indexed comes back empty, say the content was not found in what was indexed rather than
that it is not in the video.

Identifiers are copied, never composed. content_id is the source.source_id that media-processing
reports for the media on every result: for media you hold but have not found here, take it from
probe_video, then check get_index_state with it before deriving anything. chunk_id is an opaque
per-moment key that only this server's results carry. Never invent, guess, shorten or derive either:
a checksum, filename, title, URI or timecode is not a content_id, and no tool here converts one into
one. A well-formed but wrong identifier returns an empty result, never an error.

Time is nanoseconds on the asset's own timeline: 0 is its start and 1 second is 1_000_000_000, so
42s is 42000000000 and 1:30 is 90000000000. Ranges are half-open [from_ns, to_ns) and match by
overlap, not containment. Every moment also arrives with a `timecode` already formatted - quote that
rather than converting nanoseconds yourself, and use the raw numbers only as arguments to a next call.

tenant selects the index partition and is deployment configuration, not a search filter: omit it
unless an operator or the caller named one, and the deployment's own tenant applies. Do not probe
tenant names.

Each tenant has one embedding model, which embeds every moment indexed and every query searched in
it; get_index_state reports it. It is chosen with select_embedding_model, and only while the tenant's
index is empty, because vectors of two models cannot be compared. Changing it on a populated index
means clear_index, then select_embedding_model, then indexing everything again; never do that unless
you were asked to. The reranker is separate and per search: search's model_id names it.
"""


def _tenant_or_default(tenant: str | None) -> str:
    """Resolved per call rather than baked into a signature, so a single-tenant deployment's
    DEFAULT_TENANT applies to every caller that names none."""
    return config.DEFAULT_TENANT if tenant is None else tenant


async def _tenant_profile(tenant: str) -> profiles.EmbeddingProfile:
    """The tenant's embedding profile, read in its own short checkout so the embedding call that
    needs it runs with no connection held."""
    async with db.acquire() as conn:
        return await profiles.tenant_embedding_profile(conn, tenant)


def _classifications_or_default(allowed: Sequence[str] | None) -> tuple[list[str], str]:
    """The classifications a read returns, and whether the caller or the deployment chose them.
    Resolved per call, like the tenant, and never empty: a caller that names none gets
    DEFAULT_ALLOWED_CLASSIFICATIONS, not every classification."""
    if allowed is None:
        return list(config.DEFAULT_ALLOWED_CLASSIFICATIONS), "default"
    return list(dict.fromkeys(allowed)), "caller"


_MAX_ARGUMENT_ERRORS = 5


def _argument_failure(exc: ValidationError) -> ToolError:
    """The argument-validation failure the SDK reports, cut down to which argument failed and why.

    The SDK's own text is pydantic's: it echoes every rejected value back and ends in a link to
    pydantic's documentation, which says nothing the field path and the reason do not, and repeats
    whatever the caller sent. A failure whose cause is not pydantic's is passed on as the SDK
    worded it."""
    cause = exc.__cause__
    if not isinstance(cause, PydanticValidationError):
        return ToolError(str(exc))
    errors = cause.errors(include_url=False, include_input=False, include_context=False)
    shown = []
    for e in errors[:_MAX_ARGUMENT_ERRORS]:
        loc = ".".join(str(part) for part in e["loc"])
        shown.append(f"{loc}: {e['msg']}" if loc else e["msg"])
    more = len(errors) - _MAX_ARGUMENT_ERRORS
    noun = "validation error" if len(errors) == 1 else "validation errors"
    return ToolError(
        f"{len(errors)} argument {noun}: " + "; ".join(shown) + (f" (and {more} more)" if more > 0 else "")
    )


class _CallerFacingErrors(Middleware):
    """What a failed tool call turns into before the SDK reports it.

    A ToolError is a refusal this server chose to make, and its message is the one the caller acts
    on. When the SDK masks an unforeseen exception (a database or gateway error, a bug), it wraps
    the original exception in a plain `ToolError` as `__cause__` and skips the traceback for
    HTTP-status errors; log that original exception on this server's logger so the operator sees
    the detail and traceback, never the caller."""

    async def on_call_tool(self, context, call_next):
        try:
            return await call_next(context)
        except ValidationError as exc:
            raise _argument_failure(exc) from None
        except ToolError as exc:
            is_masked = (
                not isinstance(exc, (InvalidRequest, BudgetExceeded, RecordNotWritten))
                and exc.__cause__ is not None
                and not isinstance(exc.__cause__, FastMCPError)
            )
            if is_masked:
                logger.error("tool %s failed", context.message.name, exc_info=exc.__cause__)
            raise


# Masked: an exception the code did not raise for the caller (a database, gateway or library error) is
# reported by tool name only, since its text can name hosts, tables or values. Errors meant for the
# caller are ToolErrors (errors.py, RecordNotWritten), which pass as is; _CallerFacingErrors logs the
# masked ones and cuts argument validation errors down to the field and the reason.
mcp = FastMCP("Video Curation", instructions=INSTRUCTIONS, mask_error_details=True, middleware=[_CallerFacingErrors()])


def _require_ordered_window(from_ns: int | None, to_ns: int | None) -> None:
    """A reversed window is an error to Postgres (an int8range cannot end before it starts), so it
    is refused here, before anything is embedded. Equal bounds are an empty window, which Postgres
    accepts and which simply matches nothing."""
    if from_ns is not None and to_ns is not None and from_ns > to_ns:
        raise InvalidRequest("from_ns must not be greater than to_ns: the window is [from_ns, to_ns)")


@asynccontextmanager
async def _embedding_call(tool: str) -> AsyncGenerator[None, None]:
    """Report a failed embedding request as a fixed message. What the gateway or the HTTP client
    said names the deployment's internal URL, so it goes to the log and not to the caller."""
    try:
        yield
    except Exception:
        logger.exception("%s: the embedding request failed", tool)
        raise ToolError(
            "the embedding service could not embed the text; retry later, and report it if it persists"
        ) from None


@asynccontextmanager
async def _budget(seconds: float, tool: str) -> AsyncGenerator[None, None]:
    """Bound one read tool's whole call, as a backstop behind the timeouts on the individual
    dependencies it waits on. Those timeouts are what a request should normally be shaped by - each
    one degrades or fails with something specific to say - so reaching this budget means one of them
    was escaped, and the useful thing left to do is fail with a bound the caller can act on rather
    than hold a request open indefinitely.

    Only the timeout raised by this budget is relabelled. A deadline that expired further in keeps
    its own message, so the failure names the step that actually ran out of time.
    """
    deadline = asyncio.timeout(seconds)
    try:
        async with deadline:
            yield
    except TimeoutError:
        if not deadline.expired():
            raise
        raise BudgetExceeded(
            f"{tool} did not complete within its {seconds:g}s budget; narrow the request or retry"
        ) from None


async def _record_trace(**fields: Any) -> None:
    """Write one search trace, or fail the search it records.

    A search whose trace is lost is a result nobody can later account for, so a failure anywhere in
    this step, checkout included, withholds the result. The whole step gets its own short bound, so a
    stalled trace write fails within that bound rather than holding a finished search open.
    """
    try:
        async with asyncio.timeout(config.SEARCH_TRACE_BUDGET_S):
            async with db.acquire(timeout=config.SEARCH_TRACE_BUDGET_S) as conn:
                await log_search(conn, **fields)
    except Exception as exc:
        logger.warning("search trace not recorded", exc_info=True)
        raise RecordNotWritten("search could not record its trace, so its results are withheld; retry") from exc


def _trace_entry(row: dict) -> dict:
    """One returned moment as its search trace records it. A null rerank_score is the recorded trace
    of a query the reranker was down for."""
    return {
        "content_id": row["content_id"],
        "chunk_id": row["chunk_id"],
        "retrieval_score": _as_float(row.get("score")),
        "dense_score": _as_float(row.get("dense_score")),
        "sparse_score": _as_float(row.get("sparse_score")),
        "rerank_score": _as_float(row.get("rerank_score")),
        "classification": row["classification"],
        "duplicate_count": row.get("duplicate_count", 1),
    }


def _as_float(value) -> float | None:
    return None if value is None else float(value)


async def _record_read(conn, tool: str, **fields: Any) -> None:
    """Write one read audit on the connection the read used, or fail the call it records."""
    try:
        await log_read(conn, tool=tool, **fields)
    except Exception as exc:
        logger.warning("%s audit not recorded", tool, exc_info=True)
        raise RecordNotWritten(f"{tool} could not record its audit, so its result is withheld; retry") from exc


# retrieve_evidence and get_index_state read this server's own store and change nothing in it: the
# audit row each writes records the read, as search's trace does, and is not index state. Safe to
# call, safe to repeat, closed domain.
_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

# search and create_text_embedding write nothing either, but each calls a model on the external
# gateway, so their answers depend on something outside this server - hence openWorldHint, which is
# true exactly for the tools that call the gateway.
_READ_ONLY_EXTERNAL = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=True
)

# index_chunk and reindex write to this server's database. Idempotent because index_chunk upserts a
# moment on (content_id, tenant, chunk_id) and replaces the rows derived beneath it, and reindex
# rewrites the row it re-embeds in place. Non-destructive because neither ever deletes a moment or
# touches an unrelated one: the only rows index_chunk clears are the moment's own earlier derivation,
# which the same call rewrites. Open-world because each embeds through the gateway.
_WRITES_INDEX = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=True
)

# select_embedding_model changes which model the tenant's index is built with, a row of this server's
# own store, and is refused unless the index is empty, so it never touches a moment. Idempotent
# because selecting the model in effect changes nothing; closed-world because it calls no model.
_CONFIGURES_INDEX = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)

# delete_content and clear_index remove index rows for good, so they are destructive. Idempotent
# because a repeated deletion finds nothing left and removes nothing more. Closed-world because they
# touch only this server's own store and call no model.
_DELETES_INDEX = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False
)


# ---------------------------------------------------------------------------
# search (unified dense/hybrid query entry point)
# ---------------------------------------------------------------------------
# Each parameter is an MCP tool argument: the signature is the tool's published schema.
@mcp.tool(title="Search indexed video and audio moments", annotations=_READ_ONLY_EXTERNAL)
async def search(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    query: QueryArg,
    tenant: TenantArg = None,
    top_n: TopNArg = 10,
    content_id: SearchContentIdArg = None,
    strategy: StrategyArg = "hybrid",
    allowed_classifications: AllowedClassificationsArg = None,
    from_ns: SearchFromNsArg = None,
    to_ns: SearchToNsArg = None,
    source_type: SourceTypeArg = None,
    job_id: ReadJobIdArg = None,
    model_id: SearchModelIdArg = None,
) -> SearchResult:
    """Find moments in indexed video and audio by natural-language description, matching your query
    against each moment's own indexed text - captions and detected-object labels for a visual moment,
    the spoken words for a transcript segment - then reranking the matches with a cross-encoder so the
    best are at the top. A frame or event moment's text carries no speech, so narrow to
    source_type="transcript_segment" when the question is about what was said.

    Use when you have a description of what you are looking for ("a player releases a jump shot",
    "someone says the discount code") - with a content_id to stay inside one asset, or without one to
    search the whole tenant corpus. Search here before
    reaching for tools that caption, detect or transcribe: if the moment is already indexed this
    answers in one call, whereas re-deriving it re-runs those models over the source.
    Optionally narrow to a time window (from_ns/to_ns, both or neither) or a moment kind
    (source_type) when you already know roughly where or what you are looking for - both are plain
    filters evaluated alongside tenant/content_id, not applied to an already-ranked result.

    Do NOT use when you have a timecode but no description at all (use retrieve_evidence with
    from_ns/to_ns to list every moment in a window with no ranking; this tool always requires a
    query), or when you need a moment's source URI, artifact references, or the individual captions,
    detected objects and overlapping spoken lines behind it (use retrieve_evidence with its chunk_id).

    Returns a `chunks` list, best first, each entry carrying content_id, chunk_id, its timecode and
    start_ns/end_ns, fused_caption, its modality ("visual" or "speech"), matched_by naming which
    retrieval signal found it, its retrieval_score and rerank_score, and an access_policy naming the
    tenant, the classification and which filter admitted it. The list is already in the order to
    present; quote each moment's timecode rather than converting its nanoseconds yourself. Call
    retrieve_evidence once per moment you intend to cite.

    Reranking is automatic and not separately callable: a pool wider than top_n is retrieved, reranked
    and then cut to top_n. The pool is 30 moments for any top_n up to 10, then three times top_n up to
    100, so raising top_n past 10 also makes the rerank call larger. Reranking costs a second model
    call on every search. If the reranker is unavailable the results still come
    back, ordered by retrieval score alone, with rerank_score null - so treat a null rerank_score as
    "these were not reranked" rather than reporting them as reranked. The top-level reranker_model
    names which model produced every rerank_score in this response, and is null exactly when they are.
    model_id picks the reranker from those the deployment offers; omit it for the default. The query
    is always embedded with the tenant's embedding model, which embedding_model names.
    rerank_score orders the list and is not a percentage or a confidence: it is comparable only
    against the other scores in this one response, so never report it to a user as a match quality.
    retrieval_score is the same kind of number for the order before reranking.

    Only the classifications in allowed_classifications are searched, and omitting it searches the
    deployment's default (public and internal unless the operator changed it), never confidential or restricted content.

    An empty `chunks` list can also mean a mistyped tenant or content_id, content of a classification
    the filter excludes, or moments whose embedding is not built yet. Check with get_index_state: if
    the asset is not indexed, derive and index_chunk it and search again. If the embedding service is
    unreachable this fails with an error instead, never with an empty list. Every search is recorded,
    with the job_id your runtime gave you when you pass one; a search that cannot be recorded fails
    with an error rather than returning results.
    """
    if (from_ns is None) != (to_ns is None):
        raise InvalidRequest("pass both from_ns and to_ns to narrow by time, or neither")
    _require_ordered_window(from_ns, to_ns)
    reranker = profiles.rerank_model(model_id)
    tenant = _tenant_or_default(tenant)
    classifications, classification_filter_source = _classifications_or_default(allowed_classifications)

    # Five phases, and which of them hold a pooled connection is the point of the ordering: the two
    # model-gateway calls run with no connection checked out, so a query occupies a connection for
    # its own database work and nothing else. The checkouts are sequential and never overlap.
    async with _budget(config.SEARCH_BUDGET_S, "search"):
        profile = await _tenant_profile(tenant)
        async with _embedding_call("search"):
            embedding = await generate_embedding(query, profile, is_query=True)

        trace = new_trace(top_n)
        async with db.acquire() as conn:
            candidates = await retrieve_candidates(
                conn,
                trace,
                tenant=tenant,
                query_text=query,
                embedding=embedding,
                strategy=strategy,
                content_id=content_id,
                allowed_classifications=classifications,
                vector_namespace=profile.namespace,
                from_ns=from_ns,
                to_ns=to_ns,
                source_type=source_type,
            )

        chunks = await rank_candidates(
            query,
            candidates,
            top_n=top_n,
            trace=trace,
            reranker=reranker,
        )

    # Outside the search budget: the result is complete by this point, so a trace step that is slow or
    # cancelled by that budget would fail a search the caller could have used.
    #
    # A second checkout rather than a write folded into the first: the rerank scores worth
    # recording only exist once ranking has run, and deferring the whole trace to a background
    # task would trade a short checkout for unbounded task growth and traces lost at shutdown.
    #
    # The trace reads the retrieved rows, not the projected ones. Every per-leg score is
    # deliberately absent from the advertised result - uncalibrated numbers a caller cannot
    # interpret, and a temptation to re-rank by hand - but they are exactly what makes a recorded
    # query diagnosable later, so this has to run before the projection drops them.
    await _record_trace(
        tenant=tenant,
        job_id=job_id,
        query_text=query,
        normalized_spec={
            "mode": strategy,
            "content_id": content_id,
            "top_n": top_n,
            "from_ns": from_ns,
            "to_ns": to_ns,
            "source_type": source_type,
            "model_id": model_id,
        },
        candidate_counts={
            "pool_size": trace.get("pool_size"),
            "per_leg_requested": trace.get("per_leg_requested"),
            "dense": trace.get("dense_leg_count"),
            "sparse": trace.get("sparse_leg_count"),
            "fused": trace.get("fused_count"),
            "after_collapse": trace.get("after_collapse"),
            "returned": len(chunks),
            "effective_ef_search": trace.get("effective_ef_search"),
        },
        results=[_trace_entry(c) for c in chunks],
        # The chosen reranker whether or not it answered: the result names one only when it
        # scored the pool, and policy_decisions says what happened.
        models={
            "embedding": {
                "model": profile.model,
                "revision": profile.revision or None,
                "vector_namespace": profile.namespace,
            },
            "reranker": {"model": reranker.model, "revision": reranker.revision or None},
        },
        policy_decisions={
            "tenant": tenant,
            "allowed_classifications": classifications,
            "admitted_by": classification_filter_source,
            "reranker_outcome": trace.get("reranker_outcome"),
        },
        missing_content_id=content_id if not chunks else None,
    )

    return SearchResult.model_validate(
        {
            "chunks": [
                wire.search_chunk(row, tenant=tenant, admitted_by=classification_filter_source) for row in chunks
            ],
            "reranker_model": trace.get("reranker_model"),
            "embedding_model": profile.model,
        }
    )


# ---------------------------------------------------------------------------
# retrieve_evidence: the identifier-addressed read path, in two modes.
#
# One tool rather than two because both answer "what is at this address in the index", differing only
# in whether the address is a single key or a time window. The cost of merging them is that the
# response weight per moment differs by mode - a time window can cover hundreds of moments, so
# resolving each one's observations would be two extra queries per moment and a payload far larger
# than the caller asked for. Window mode therefore returns the same fields with a null observation
# list, distinct from the empty list a resolved moment with nothing recorded gets, and the caller
# re-addresses any single moment it needs.
# ---------------------------------------------------------------------------
# Each parameter is an MCP tool argument: the signature is the tool's published schema.
@mcp.tool(title="Resolve moments to their source and evidence", annotations=_READ_ONLY)
async def retrieve_evidence(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    content_id: ContentIdArg,
    chunk_id: EvidenceChunkIdArg = None,
    from_ns: FromNsArg = None,
    to_ns: ToNsArg = None,
    limit: WindowLimitArg = None,
    offset: WindowOffsetArg = None,
    tenant: TenantArg = None,
    allowed_classifications: AllowedClassificationsArg = None,
    job_id: ReadJobIdArg = None,
) -> list[Evidence]:
    """Resolve video or audio moments of one asset to their provenance: which source asset and time
    span each came from, its artifact references, and - for a single named moment - the individual
    caption, detected-object and transcript text underlying it, including spoken lines overlapping
    its time span.

    Address the moments one of exactly two ways, never both and never neither:
      * chunk_id - one moment, with its underlying observations resolved. Use this once per moment you
        are about to quote, cite or show. Search results deliberately omit provenance, so this is the
        only way to get a citable source URI, and the only way to read the individual captions and
        spoken lines behind a fused caption.
      * from_ns + to_ns - the moments overlapping that nanosecond window, in time order. Use it to
        enumerate what is indexed around a moment you already found, or to widen from one moment to
        its neighbours. Underlying observations are NOT resolved in this mode - every row comes back
        with a null observation list - so call again with a chunk_id for any moment whose detail you
        actually need. This mode is paged: it returns at most `limit` moments, 50 by default, so a
        wide window gives you the start of the window rather than all of it. Narrow from_ns/to_ns
        around what you are actually asking about instead of paging through an asset. To ask instead
        how completely an asset was indexed, use get_index_state, which answers that as one summary
        rather than as every row.

    Do NOT use to search: neither mode takes a query and neither ranks by relevance, so this cannot
    find content by description - use search for that, then bring its content_id and chunk_id here.
    Window mode returns time order, not relevance order, and nothing here will score the moments in a
    window for you: read their fused_text and judge them yourself.

    Returns one entry per moment - a list in both modes, so a single moment comes back as a list of one
    - each with the source URI, its timecode and start_ns/end_ns, whether upstream measured a
    timeline discontinuity inside it, its fused text (the same text search reports as
    fused_caption), its access_policy (tenant, classification and which filter admitted it),
    references to the artifacts behind it, and its observations when they were resolved. A null
    observation list means this mode did not look them up; an empty one means the fused text is all
    that was recorded. Text and references only: this server returns no media bytes for any
    classification, so you can cite a moment but cannot supply the clip.

    A full page is not evidence the window ended there: it means the limit was reached, so there may
    be more moments after the last one returned.

    Only moments of the classifications in allowed_classifications are resolved, and omitting it
    resolves the deployment's default (public and internal unless the operator changed it), never confidential or
    restricted content.

    An empty list can also mean a content_id or chunk_id that was invented rather than copied
    verbatim, the wrong tenant, content of a classification the filter excludes, a window given in
    seconds or milliseconds instead of nanoseconds, an offset past the end of the window, or an asset
    that was never indexed. Confirm with get_index_state before concluding anything from it.

    Every call is audited with what it exposed, and with the job_id your runtime gave you when you
    pass one; a call that cannot be audited fails with an error rather than returning evidence.
    """
    by_key = chunk_id is not None
    by_window = from_ns is not None or to_ns is not None
    if by_key and by_window:
        raise InvalidRequest(
            "pass either chunk_id or from_ns/to_ns, not both: chunk_id already identifies one "
            "moment's exact time span, so a window cannot narrow it further"
        )
    if not by_key and not by_window:
        raise InvalidRequest(
            "pass either chunk_id (one moment, with its observations) or from_ns and to_ns (every "
            "moment overlapping that nanosecond window)"
        )
    if by_window and (from_ns is None or to_ns is None):
        raise InvalidRequest("time-window mode needs both from_ns and to_ns")
    _require_ordered_window(from_ns, to_ns)
    # Paging arguments belong to the mode that returns more than one row. Ignoring them beside a
    # chunk_id would answer as if they had been applied.
    if by_key and (limit is not None or offset is not None):
        raise InvalidRequest(
            "limit and offset apply to time-window mode only: chunk_id resolves exactly one moment, "
            "so there is nothing to page through"
        )

    tenant = _tenant_or_default(tenant)
    classifications, classification_filter_source = _classifications_or_default(allowed_classifications)
    async with _budget(config.RETRIEVE_EVIDENCE_BUDGET_S, "retrieve_evidence"):
        async with db.acquire() as conn:
            if by_key:
                request = {"mode": "moment", "chunk_id": chunk_id}
                row = await resolve_moment(
                    conn,
                    content_id=content_id,
                    chunk_id=chunk_id,
                    tenant=tenant,
                    allowed_classifications=classifications,
                )
                rows = [row] if row is not None else []
            else:
                limit = DEFAULT_WINDOW_LIMIT if limit is None else limit
                offset = offset or 0
                request = {
                    "mode": "window",
                    "from_ns": from_ns,
                    "to_ns": to_ns,
                    "limit": limit,
                    "offset": offset,
                }
                rows = await resolve_range(
                    conn,
                    content_id=content_id,
                    # Both set: a half-open window was refused above.
                    from_ns=cast(int, from_ns),
                    to_ns=cast(int, to_ns),
                    tenant=tenant,
                    allowed_classifications=classifications,
                    limit=limit,
                    offset=offset,
                )
            # Written in the read's own transaction, which the connection commits on release before
            # anything is returned, so evidence that cannot be accounted for is never exposed.
            await _record_read(
                conn,
                "retrieve_evidence",
                tenant=tenant,
                job_id=job_id,
                source_id=content_id,
                request=request,
                exposed=[row["chunk_id"] for row in rows],
                found=bool(rows),
                allowed_classifications=classifications,
                classification_filter_source=classification_filter_source,
            )
    return [
        Evidence.model_validate(wire.evidence_moment(row, tenant=tenant, admitted_by=classification_filter_source))
        for row in rows
    ]


# ---------------------------------------------------------------------------
# get_index_state: the "is this asset indexed at all" gate in front of derivation.
# ---------------------------------------------------------------------------
@mcp.tool(title="Check whether an asset or a job's work is indexed and searchable", annotations=_READ_ONLY)
async def get_index_state(
    content_id: IndexStateContentIdArg = None,
    tenant: TenantArg = None,
    chunk_id: OptionalChunkIdArg = None,
    job_id: IndexStateJobIdArg = None,
) -> IndexState:
    """Report how much of an asset is indexed and searchable, and under which embedding
    configuration, or what an indexing job did. Check this before deriving anything: it is what tells
    you whether an asset needs captioning and transcribing at all, and it is the diagnostic to reach
    for when a search or a lookup comes back unexpectedly empty.

    Pass content_id to ask about one asset, job_id to ask about the work your runtime ran under that
    job, both, or neither to ask only about the tenant as a whole: its embedding model and how many
    moments it holds. Use it to confirm a content_id exists in this tenant at all, to see how many moments
    it has and what stretch of its timeline they cover, to check that their embeddings are built in
    the current vector namespace rather than queued or superseded, or to see how many bundles a job's
    index_chunk calls indexed, skipped and failed. Only a moment whose embedding is built can be
    returned by search, so an asset can be fully present here and still invisible to search.

    Do NOT use to retrieve content: it returns index bookkeeping only, with no caption text, no
    artifact references and no relevance ordering. Use search to find content and retrieve_evidence to
    resolve it. It also cannot enumerate a tenant's assets, only report on a content_id or job_id you
    already have. For media you hold, the content_id is the source.source_id probe_video reports.

    Returns `job` (null without a job_id) and `assets`: one summary per asset, not a row per moment -
    how many moments exist, how many of those search can return, how many are pending or stale,
    which vector namespaces and pipeline versions built them, how many of each kind there are, and the
    span of the timeline they cover. With a content_id, `assets` holds that one asset; with only a
    job_id, every asset the job wrote moments of, up to a bound that assets_truncated reports. Pass a
    chunk_id with a content_id to narrow the asset's summary to one moment.

    moment_count above zero means the asset was indexed; it does not prove it was indexed completely.
    Moments commit one at a time, so a run that stopped part-way leaves an asset that looks present
    but covers only part of its timeline - compare coverage against the asset's real duration to see
    that. searchable below moment_count means some of what is present cannot be found.

    moment_count zero, or a job with zero calls, means this tenant holds nothing matching: the asset
    was never ingested here, the tenant is wrong, or the identifier was constructed instead of copied
    from probe_video's source.source_id or an earlier result. Never guess an identifier. Every call is
    audited; a call that cannot be audited fails with an error rather than reporting.
    """
    if chunk_id is not None and content_id is None:
        raise InvalidRequest("chunk_id narrows one asset's summary, so it needs a content_id")
    tenant = _tenant_or_default(tenant)
    async with _budget(config.INDEX_STATE_BUDGET_S, "get_index_state"):
        async with db.acquire() as conn:
            profile = await profiles.tenant_embedding_profile(conn, tenant)
            moments = await tenant_moment_count(conn, tenant)
            job = await job_summary(conn, tenant, job_id) if job_id is not None else None
            truncated = False
            if content_id is not None:
                content_ids = [content_id]
            elif job_id is not None:
                content_ids, truncated = await job_assets(conn, tenant, job_id, MAX_INDEX_STATE_ASSETS)
            else:
                content_ids = []
            rows = await _get_index_state(
                conn,
                tenant,
                content_ids,
                chunk_id,
                vector_namespace=profile.namespace,
            )
            exposed = [row["content_id"] for row in rows if row["moment_count"] > 0]
            await _record_read(
                conn,
                "get_index_state",
                tenant=tenant,
                job_id=job_id,
                source_id=content_id,
                request={"chunk_id": chunk_id},
                exposed=exposed,
                found=bool(exposed) or bool(job and job["calls"]) or bool(moments),
            )
    return IndexState.model_validate(
        wire.index_state(
            tenant=tenant,
            current_vector_namespace=profile.namespace,
            embedding_model=profile.model,
            tenant_moment_count=moments,
            job=wire.job_summary(job, job_id) if job is not None and job_id is not None else None,
            assets=[wire.asset_state(row, chunk_id) for row in rows],
            assets_truncated=truncated,
        )
    )


# ---------------------------------------------------------------------------
# index_chunk: the only path that creates index rows. reindex writes too, but only re-embeds rows this
# tool already wrote.
#
# Takes many bundles per call rather than one. Under agent-driven ingestion an asset is already tens
# of derivation calls; making the write one call per moment on top of that doubles the round trips
# for work that is a loop. Each moment still commits on its own (see ingest_chunk), so a run
# that stops part-way leaves what it wrote in place and re-running replaces rather than duplicates.
#
# A per-bundle failure is reported, not raised: one frame whose caption came back malformed should not
# discard the other twenty-nine moments already fused in the same call.
# ---------------------------------------------------------------------------
@mcp.tool(title="Index video or audio moments so search can find them", annotations=_WRITES_INDEX)
async def index_chunk(
    bundles: BundlesArg,
    classification: IndexClassificationArg,
    tenant: TenantArg = None,
    job_id: JobIdArg = None,
    model_id: IndexModelIdArg = None,
) -> IndexChunkResult:
    """Make video or audio moments searchable. This is the only way anything enters the index.

    Call it after you have derived content - sampled frames, captioned them, detected objects,
    transcribed speech - and before you answer the question that made you derive it. Nothing else
    writes the index: if you answer from captions you collected and skip this, the work is discarded
    and the next identical question re-runs every one of those models. Fusing and
    embedding happen here, so the descriptors never round-trip through you.

    Search first, index second. Call get_index_state or search, and derive and index only what came
    back empty. Indexing a moment again replaces it, its captions and detections included, so
    repeating a call is safe and never duplicates - but it is never free, because the embedding runs
    again either way. A transcription by a different model or tool version is a separate set of
    speech moments rather than a replacement.

    Pass the classification you were given for the media; it is required, belongs to the asset and
    applies to every moment of the call. An asset already indexed under a different classification
    keeps it, and its entries come back "failed" naming both.

    Send the moments you derived in calls of up to 30 entries. Each entry is one moment, carrying
    the media-processing results it came from cut to its own image's entries; supply the asset's
    `duration_ns` on their `source` block when you probed it, so a later caller can tell how much of
    the asset the indexed moments cover. Pass the job_id your runtime gave you, if any, on every call
    of that job.

    Every moment is embedded with the tenant's embedding model. Pass that model as model_id when your
    pipeline chose one, and the call is refused with nothing written if the tenant's model differs.

    Only text is embedded, so captions, detected object labels and transcript text are what become
    searchable, while detection boxes and confidences are kept as relational metadata for
    retrieve_evidence. A moment carrying no text of any kind cannot be indexed and comes back as
    "skipped" with nothing written - the normal outcome for a silent, uncaptioned frame, not a failure
    to retry. Speech in a language this deployment does not index is skipped the same way. A caption
    or detection that failed or was cancelled upstream is different: that moment fails with
    upstream_failed, because its text is unknown rather than empty.

    Returns counts of indexed, skipped and failed moments, the content_ids the call wrote to (one if
    every bundle came from the same asset), and one result entry per bundle in the order given
    carrying that bundle's chunk_id and, when it was skipped or failed, a reason_code to branch on.
    Copy those identifiers forward rather than composing one. Moments commit individually, so a
    failure part-way through leaves the earlier ones searchable; a non-zero `failed` means the asset
    is searchable but less completely described than what you passed.
    """
    # Three phases, not fuse-embed-write per bundle: fusing every bundle first means every
    # embeddable descriptor is known before any network call, so they can be embedded in as few
    # gateway round trips as possible instead of one round trip per bundle. results is pre-sized and
    # filled by index rather than appended to, so phase order never determines response order.
    tenant = _tenant_or_default(tenant)
    results: list[dict[str, Any] | None] = [None] * len(bundles)
    descriptors: list[dict | None] = [None] * len(bundles)

    keys: list[tuple[str | None, str | None]] = [(None, None)] * len(bundles)
    for i, bundle in enumerate(bundles):
        try:
            prepared = prepare_bundle(bundle)
            keys[i] = (prepared.content_id, prepared.chunk_id)
            descriptors[i] = fuse_prepared(prepared)
        except (FusionSkipped, AttributeError, KeyError, TypeError, ValueError) as exc:
            results[i] = _fusion_outcome(exc, keys[i][1])

    # Opened before any moment is written and before the embedding round trips, so a call whose
    # record cannot be written fails as a whole and writes nothing. A call naming another model than
    # the tenant's is refused before the record, since it was never meant for this index.
    async with db.acquire() as conn:
        profile = await profiles.tenant_embedding_profile(conn, tenant)
        if model_id is not None and model_id != profile.model:
            raise InvalidRequest(
                f"{EMBEDDING_MODEL_MISMATCH}: model_id {model_id!r} is not tenant {tenant!r}'s embedding model "
                f"({profile.model!r}); nothing was indexed. Select it with select_embedding_model "
                f"on an empty index, or index with the tenant's model"
            )
        record_id = await sw.create_indexing_record(
            conn,
            tenant=tenant,
            job_id=job_id,
            classification=classification,
            bundle_count=len(bundles),
            outcomes=[
                sw.bundle_outcome(i, r["status"], r["reason_code"], *keys[i])
                for i, r in enumerate(results)
                if r is not None
            ],
        )
        await conn.commit()

    pending = [(i, d) for i, d in enumerate(descriptors) if d is not None]
    embeddings = await generate_embeddings_batched(
        [descriptor["fused_caption"] for _, descriptor in pending],
        profile,
    )

    async with db.acquire() as conn:
        for (i, descriptor), embedding in zip(pending, embeddings):
            if isinstance(embedding, Exception):
                # The gateway's own text stays in the log: it can name backends, hosts or keys.
                logger.warning("embedding failed for chunk %s: %r", descriptor["chunk_id"], embedding)
                results[i] = _outcome(
                    "failed",
                    "embedding_failed",
                    "embedding failed; retry this moment",
                    descriptor["chunk_id"],
                )
                await _record_failure(conn, record_id, i, descriptor, "embedding_failed")
                continue
            try:
                await ingest_chunk(
                    conn,
                    descriptor,
                    tenant=tenant,
                    embedding=embedding,
                    classification=classification,
                    profile=profile,
                    job_id=job_id,
                    record_id=record_id,
                    bundle=i,
                )
            # pylint: disable-next=broad-exception-caught
            except Exception as exc:  # noqa: BLE001 - one moment's failure must not lose the others
                await conn.rollback()
                # The two refusals the write path decides on carry a message written for the caller. Anything
                # else is the database's own text, which names hosts, roles and constraints.
                if isinstance(exc, BundleRejected):
                    reason_code, reason = exc.reason_code, str(exc)
                elif isinstance(exc, sw.ClassificationMismatch):
                    reason_code, reason = "classification_mismatch", str(exc)
                else:
                    # A database error's text names tables, constraints and values: logged, not returned.
                    logger.warning("moment %s not written", descriptor["chunk_id"], exc_info=True)
                    reason_code, reason = "write_failed", "the moment could not be written; retry"
                results[i] = _outcome("failed", reason_code, reason, descriptor["chunk_id"])
                await _record_failure(conn, record_id, i, descriptor, reason_code)
                continue
            results[i] = {"status": "indexed", "chunk_id": descriptor["chunk_id"]}

    counts = {
        status: sum(r is not None and r["status"] == status for r in results)
        for status in ("indexed", "skipped", "failed")
    }
    # Reported once for the call rather than repeated on every entry: a call indexes one asset's
    # moments, so a per-entry copy is the same identifier tens of times over. Ordered by first
    # appearance rather than sorted, so the usual single-asset case reads as what was passed.
    content_ids = list(dict.fromkeys(d["content_id"] for d in descriptors if d is not None and d.get("content_id")))
    return IndexChunkResult.model_validate({**counts, "content_ids": content_ids, "results": results})


def _outcome(status: str, reason_code: str, reason: str, chunk_id: str | None = None) -> dict:
    return {"status": status, "chunk_id": chunk_id, "reason_code": reason_code, "reason": reason}


def _fusion_outcome(exc: Exception, chunk_id: str | None) -> dict:
    """A bundle that fusion did not turn into a moment, naming the moment once its key is known."""
    if isinstance(exc, FusionSkipped):
        return _outcome("skipped", exc.reason_code, str(exc), chunk_id)
    if isinstance(exc, BundleRejected):
        return _outcome("failed", exc.reason_code, str(exc), chunk_id)
    # A bundle of the wrong shape is that bundle's own defect, whatever nested value is wrong.
    return _outcome("failed", "malformed_bundle", f"malformed bundle: {exc}", chunk_id)


async def _record_failure(conn, record_id, bundle: int, descriptor: dict, reason_code: str) -> None:
    """Count one failed moment on the call's record. The moment itself was never written, so a
    record that cannot be updated here undercounts failures without misreporting the index."""
    try:
        await sw.record_outcome(
            conn,
            record_id,
            sw.bundle_outcome(
                bundle,
                "failed",
                reason_code,
                content_id=descriptor["content_id"],
                chunk_id=descriptor["chunk_id"],
            ),
        )
        await conn.commit()
    # The per-bundle report is still returned.
    except Exception:  # noqa: BLE001  # pylint: disable=broad-exception-caught
        await conn.rollback()
        logger.warning("could not count a failed moment on indexing record %s", record_id, exc_info=True)


# ---------------------------------------------------------------------------
# delete_content: the only path that removes index rows.
# ---------------------------------------------------------------------------
@mcp.tool(title="Permanently delete an asset from the index", annotations=_DELETES_INDEX)
async def delete_content(
    content_id: ContentIdArg,
    tenant: TenantArg = None,
    source_type: DeleteSourceTypeArg = None,
    job_id: DeleteJobIdArg = None,
) -> DeleteContentResult:
    """Permanently remove one asset from the index, or only one kind of its moments. Deleted moments
    stop appearing in search and retrieve_evidence at once, for every caller, and cannot be restored:
    the only way back is deriving and indexing them again.

    Without source_type, everything this server holds for the asset goes - its moments, their
    captions, detected objects and events, its artifact references, and the asset itself with its
    classification. With source_type, only that kind of moment goes, with what lies beneath it and
    the artifact references nothing remaining cites; the asset keeps its classification and its
    other moments.

    Use it when content has to leave the index, to retire a superseded transcription
    (source_type="transcript_segment") before indexing the new one, or to reclassify an asset:
    indexing never changes a stored classification, so reclassifying is a whole-asset deletion
    followed by index_chunk with the new classification.

    Do NOT use to refresh moments: indexing a moment again already replaces it. It never deletes
    media files, which belong to the media-processing workspace, and it removes nothing outside the
    tenant.

    Returns how many entries of each kind were removed and the id of the audit record every call
    writes. Repeating a deletion is safe and returns zero counts. All zeros also means the
    identifier was wrong or the tenant holds no such asset; check with get_index_state rather than
    trying other identifiers.
    """
    tenant = _tenant_or_default(tenant)
    async with db.acquire() as conn:
        outcome = await _delete_content(
            conn,
            tenant=tenant,
            source_id=content_id,
            source_type=source_type,
            job_id=job_id,
        )
    return DeleteContentResult.model_validate(wire.deletion(outcome, content_id, tenant, source_type, job_id))


# ---------------------------------------------------------------------------
# create_text_embedding: the embedding model, exposed directly.
#
# Every other caller of embeddings.generate_embedding is internal (ingest, search, reindex); this tool
# exists so the embedding step is inspectable when a search result is surprising and the question is
# whether the embedding or the retrieval is at fault. The vector is opt-in because the answer to that
# question is almost always the model, the dimension and the truncation flag, and the numbers
# themselves are the entire payload when they are included.
# ---------------------------------------------------------------------------
@mcp.tool(title="Embed one piece of text", annotations=_READ_ONLY_EXTERNAL)
async def create_text_embedding(
    text: EmbedTextArg,
    include_vector: IncludeVectorArg = False,
    tenant: TenantArg = None,
    job_id: EmbedJobIdArg = None,
) -> TextEmbedding:
    """Turn one piece of text into its embedding vector, using the tenant's embedding model, the same
    one that embeds its indexed moments and search queries.

    Use to confirm which embedding model and dimension the tenant is on, or when a phrase
    searched surprisingly badly and you want to know whether the model truncated it. Set
    include_vector only when you are going to compute with the numbers, such as comparing two texts by
    cosine similarity yourself; they are several hundred floats with nothing readable in them.

    Do NOT use as part of searching or indexing. `search` embeds your query for you and `index_chunk`
    embeds each moment it writes, so calling this first and passing the result anywhere is wasted work:
    no tool here accepts a vector as input.

    Returns the model that produced the vector, its dimension, whether the model's own real input
    limit forced your text to be shortened before embedding, and the vector's numbers only when
    include_vector was true.

    Every call is audited with a digest of the text, never the text itself, and with the job_id your
    runtime gave you when you pass one; a call that cannot be audited fails with an error rather
    than returning the embedding.
    """
    tenant = _tenant_or_default(tenant)
    async with _budget(config.CREATE_TEXT_EMBEDDING_BUDGET_S, "create_text_embedding"):
        profile = await _tenant_profile(tenant)
        async with _embedding_call("create_text_embedding"):
            embedding, truncated = await generate_embedding_reporting_truncation(text, profile)
    async with db.acquire() as conn:
        await _record_read(
            conn,
            "create_text_embedding",
            tenant=tenant,
            job_id=job_id,
            source_id=None,
            request={
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "text_length": len(text),
                "include_vector": include_vector,
                "model": profile.model,
                "dim": len(embedding),
                "truncated": truncated,
            },
            exposed=[],
            found=True,
        )
    return TextEmbedding(
        model=profile.model,
        dim=len(embedding),
        truncated=truncated,
        embedding=embedding if include_vector else None,
    )


# ---------------------------------------------------------------------------
# reindex: re-embedding when the deployment's vector namespace changes.
#
# Lives here rather than beside the model call because it reads and writes fusion_chunk, the schema
# this server owns.
# ---------------------------------------------------------------------------
@mcp.tool(title="Re-embed indexed moments onto the current model", annotations=_WRITES_INDEX)
async def reindex(
    model: ReindexModelArg = None,
    tenant: TenantArg = None,
    job_id: ReindexJobIdArg = None,
    limit: ReindexLimitArg = 500,
) -> ReindexResult:
    """Rebuild embeddings for moments whose vectors were built outside the tenant's current vector
    namespace (embedding model, revision and dimension), so they become searchable again.

    Use after the deployment's default embedding model or a pinned revision changes, or when
    get_index_state reports moments as "stale". Vectors from different namespaces are not
    comparable, so such a moment is invisible to search until it is re-embedded. A change of
    embedding dimension is not a reindex: the index holds one fixed dimension, so that change means
    recreating the database and indexing the content again.

    Do NOT use to index new content - it only re-embeds text already in the index, and never calls a
    captioning or ASR model. Use index_chunk for anything not indexed yet. Do not reach for it because
    a search came back empty: that is almost always content that was never described, not a stale
    vector, and re-embedding will not change the answer.

    The work runs synchronously inside this call, up to `limit` rows, as part of the tenant's one
    re-embedding run, which every call continues until it finishes. Returns the run id, its status,
    and how many of this call's rows were re-embedded, skipped and failed. A moment that index_chunk
    replaced or delete_content removed while it was being re-embedded is skipped, never overwritten.
    When `status` is "running" there is more left to do: call again to continue.

    Every row re-embedded costs an embedding call, so a whole-corpus run is a long, repeated
    operation rather than a single request.
    """
    # Every embedding call goes to the tenant's model, so a different target would only relabel
    # vectors that model produced: the stored namespace and lineage would name a model that was never
    # called, and the rows would leave the namespace search reads from.
    tenant = _tenant_or_default(tenant)
    profile = await _tenant_profile(tenant)
    if model is not None and model != profile.model:
        raise InvalidRequest(
            f"model {model!r} is not tenant {tenant!r}'s embedding model ({profile.model!r}); omit "
            f"model. A tenant's embedding model changes only through select_embedding_model on an "
            f"empty index"
        )
    # The pass runs as many short transactions as it has groups of rows to write, so there is
    # nothing for a single handler-level checkout to cover.
    report = (
        await queue_reindex(
            tenant=tenant,
            profile=profile,
            job_id=job_id,
            limit=limit,
        )
        or {}
    )
    return ReindexResult.model_validate(
        {
            "chunks": {
                "run_id": report.get("run_id"),
                "job_id": report.get("job_id"),
                "status": report.get("status"),
                "total": report.get("total", 0),
                "processed": report.get("processed", 0),
                "skipped": report.get("skipped", 0),
                "failed": report.get("failed", 0),
            },
        }
    )


# ---------------------------------------------------------------------------
# select_embedding_model: the tenant's embedding model, chosen once before anything is indexed.
# ---------------------------------------------------------------------------
@mcp.tool(title="Choose the embedding model for an empty index", annotations=_CONFIGURES_INDEX)
async def select_embedding_model(
    model_id: SelectEmbeddingModelIdArg,
    tenant: TenantArg = None,
    job_id: SelectJobIdArg = None,
) -> EmbeddingModelSelection:
    """Choose the embedding model that will embed every moment indexed into this tenant and every
    query searched in it. This is the embedding model, not the reranker: search's model_id picks a
    reranker per call.

    Call it once, before the first index_chunk or start of ingestion, when the pipeline was asked for
    a particular embedding model. Without a selection the deployment's default model applies, which
    get_index_state reports as embedding_model.

    It is refused while the tenant holds any moment, or has a reindex run open, because vectors from
    two models cannot be compared and search reads one model's vectors only. To change the model of a
    populated index, stop every indexing job writing to it, call clear_index, then this, then index
    the content again. Selecting the model already in effect changes nothing and is safe to repeat.

    Returns the model now in effect, the one before, whether this call changed it, and the vector
    namespace the tenant's moments will be built in. Every change is recorded with the job_id you
    pass.
    """
    tenant = _tenant_or_default(tenant)
    async with db.acquire() as conn:
        outcome = await profiles.select_embedding_model(
            conn,
            tenant=tenant,
            model=model_id,
            job_id=job_id,
        )
    return EmbeddingModelSelection.model_validate(wire.embedding_selection(outcome, tenant, job_id))


# ---------------------------------------------------------------------------
# clear_index: the whole tenant's index removed in one call.
# ---------------------------------------------------------------------------
@mcp.tool(title="Permanently delete a tenant's whole index", annotations=_DELETES_INDEX)
async def clear_index(
    tenant: ClearTenantArg,
    confirm_tenant: ConfirmTenantArg,
    job_id: ClearJobIdArg = None,
) -> ClearIndexResult:
    """Permanently remove every asset, moment, caption, detection, event and artifact reference the
    tenant's index holds. Nothing in the index survives, for every caller, and nothing can be
    restored: the only way back is deriving and indexing the content again.

    Use it only when you were explicitly asked to empty a tenant's index, most often to change its
    embedding model with select_embedding_model, which is refused while any moment remains. To
    remove one asset, use delete_content instead.

    Both tenant and confirm_tenant are required and must be the same name; there is no default
    tenant here. Stop every indexing job writing to this tenant first: a moment committed after the
    clear is indexed as usual. A reindex run open for the tenant is ended as superseded. The
    tenant's embedding model, and the records of what its index did, are kept. Media files are
    never touched.

    Returns how many entries of each kind were removed and the id of the audit record every call
    writes. Repeating it is safe and returns zero counts.
    """
    if confirm_tenant != tenant:
        raise InvalidRequest("confirm_tenant must equal tenant exactly; nothing was deleted")
    async with db.acquire() as conn:
        outcome = await clear_tenant(conn, tenant=tenant, job_id=job_id)
        profile = await profiles.tenant_embedding_profile(conn, tenant)
    return ClearIndexResult.model_validate(wire.clearing(outcome, tenant, job_id, profile.model))


# ---------------------------------------------------------------------------
# The one HTTP route: the deployment's readiness probe target.
#
# Every probe opens its own connection, so the pod leaves its Service while Postgres is unreachable
# and rejoins when it returns. The dimension check can't change without a redeploy, so it runs on the
# first probe that reaches Postgres and its result is kept for the life of the process.
# ---------------------------------------------------------------------------
_PROBE_TIMEOUT_S = 3
_SERVICE_NAME = "Video Curation MCP Server"
# Mutable probe state, not constants: the health route updates it.
_dimension_check_error: str | None = None  # pylint: disable=invalid-name
_dimension_check_done = False  # pylint: disable=invalid-name
# The current outage, so a database that stays unreachable is warned about once rather than on every
# probe: the error it is failing with, and how many probes in a row have failed.
_probe_failure: str | None = None  # pylint: disable=invalid-name
_probe_failures = 0  # pylint: disable=invalid-name


def _describe_probe_failure(exc: BaseException) -> str:
    if isinstance(exc, TimeoutError):
        return f"TimeoutError: no answer within {_PROBE_TIMEOUT_S} s"
    return f"{type(exc).__name__}: {exc}"


def _record_probe_failure(exc: BaseException) -> None:
    global _probe_failure, _probe_failures  # pylint: disable=global-statement
    failure = _describe_probe_failure(exc)
    _probe_failures += 1
    if failure != _probe_failure:
        logger.warning("readiness probe could not reach the database: %s", failure)
    else:
        logger.debug("readiness probe still cannot reach the database: %s", failure, exc_info=True)
    _probe_failure = failure


def _record_probe_success() -> None:
    global _probe_failure, _probe_failures  # pylint: disable=global-statement
    if _probe_failure is not None:
        # At the level the outage was reported at, so whoever saw it start also sees it end.
        logger.warning(
            "readiness probe reached the database again after %d failed probes",
            _probe_failures,
        )
    _probe_failure = None
    _probe_failures = 0


def _unhealthy(reason: str) -> JSONResponse:
    return JSONResponse(
        {"status": "unhealthy", "service": _SERVICE_NAME, "reason": reason},
        status_code=503,
    )


@mcp.custom_route("/health", methods=["GET"])
async def health_check(_request: Request) -> JSONResponse:
    global _dimension_check_error, _dimension_check_done  # pylint: disable=global-statement
    if _dimension_check_error is not None:
        return _unhealthy(_dimension_check_error)
    try:
        async with asyncio.timeout(_PROBE_TIMEOUT_S):
            async with db.probe_connection() as conn:
                await conn.execute("SELECT 1")
                if not _dimension_check_done:
                    try:
                        await db.verify_embedding_dimension(conn)
                    except db.EmbeddingDimensionMismatch as exc:
                        _dimension_check_error = str(exc)
                    _dimension_check_done = True
    except (OSError, TimeoutError, psycopg.Error) as exc:
        _record_probe_failure(exc)
        return _unhealthy("database unreachable")
    _record_probe_success()

    if _dimension_check_error is not None:
        return _unhealthy(_dimension_check_error)
    return JSONResponse({"status": "healthy", "service": _SERVICE_NAME})


# Standalone ASGI app - this module's own pod runs `uvicorn search.search_server:app`.
# Each POST is answered with one JSON body rather than an event stream: sse-starlette cancels every
# open event stream as soon as uvicorn receives SIGTERM, which cut off a call in flight, whereas
# uvicorn lets an ordinary response finish before it stops. No tool streams progress to its caller.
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
    """The connection pool lives as long as the web application. It is not opened by the MCP
    server's own lifespan because every in-memory client enters that one too, and a closed pool
    cannot be reopened. It opens before the MCP session manager starts and closes after it has
    stopped, so no call in flight loses its connection."""
    await db.pool.open()
    try:
        async with _mcp_lifespan(asgi_app):
            yield
    finally:
        await db.pool.close()


app.router.lifespan_context = _app_lifespan
