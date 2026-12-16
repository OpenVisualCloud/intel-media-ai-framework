# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Advertised argument and result contracts for the search MCP tools.

These descriptions are the only text a calling model receives for a tool or an argument, so they are
defined once here rather than per tool. Two rules they encode:

- Most wrong arguments on this server fail silently. A mistyped tenant, an invented content_id, a
  chunk key built from a timestamp and a time range given in seconds all return an empty result
  rather than an error, so each description says so. The exceptions are an unreachable embedding
  service, which `search` raises, and a classification outside the vocabulary below.
- `classification` is media-processing's own vocabulary (`SourceClassification`), restated here
  because this server never imports that one, and enforced by the same CHECK in sql/schema.sql.
  Advertising it as a Literal turns an unknown label into a validation error instead of a silently
  empty result.
"""

# pylint: disable=too-many-lines  # one module so every advertised description is reviewed together

from typing import Annotated, Any, ClassVar, Literal, get_args

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    model_serializer,
)

from . import upstream

Classification = Literal["public", "internal", "confidential", "restricted"]
CLASSIFICATIONS: tuple[str, ...] = get_args(Classification)

SkipReasonCode = Literal["no_text", "language_not_accepted"]
FailReasonCode = Literal[
    "malformed_bundle",
    "bundle_too_large",
    "unsupported_tool_contract",
    "range_past_duration",
    "classification_mismatch",
    "upstream_failed",
    "embedding_failed",
    "embedding_model_changed",
    "write_failed",
]
ReasonCode = Literal[SkipReasonCode, FailReasonCode]
REASON_CODES: tuple[str, ...] = get_args(SkipReasonCode) + get_args(FailReasonCode)

# How index_chunk's refusal of a model_id other than the tenant's embedding model begins. A call-level
# refusal carries only text, so a caller that indexes many calls under one model_id, as media-curation
# does, recognises this one by its first word and stops instead of repeating a call that cannot succeed.
EMBEDDING_MODEL_MISMATCH = "embedding_model_mismatch"

# ---------------------------------------------------------------------------
# Ceilings on how much work one call may ask for
#
# Named here rather than inlined because each one is a deliberate bound on request cost, not an
# arbitrary guard: a rejection at the schema costs the caller one clear validation error, where the
# same request accepted would occupy the server for as long as its size demanded.
# ---------------------------------------------------------------------------

# A query is embedded as a single point and matched against one or two caption sentences, so far past
# a sentence or two there is nothing left to match and the excess only widens the sparse leg's
# tsquery. Generous against any real description, and short of a pasted transcript.
MAX_QUERY_LENGTH = 2000

# Far longer than one moment's or one query's worth of text, so this rejects only a pasted document.
# Text under it but past the embedding model's own input limit is shortened by the model instead.
MAX_EMBED_TEXT_LENGTH = 20_000

# The MCP transport refuses a request body over 4 MiB before the handler runs, which fails the whole
# call with no per-bundle outcome. A bundle carries only its own image's entries, which puts one at
# upstream's own bounds just under 128 KiB, so the most bundles of the largest size, with room for the
# envelope and the other arguments, always fit (tests/contract/test_index_chunk_surface.py).
MAX_BUNDLE_BYTES = 128 * 1024
MAX_BUNDLES_PER_CALL = 30

# Each row costs an embedding call, so a limit is a duration in disguise. Low enough that one call
# finishes in a request; a whole-corpus migration is meant to be repeated calls, which is why the
# job row survives across them.
MAX_REINDEX_LIMIT = 1000

# The caller's own job identifier, recorded as given and never interpreted.
MAX_JOB_ID_LENGTH = 256

# A job can touch many assets, and each is one aggregate query's worth of state. Enough for any one
# job an agent runs over a handful of media files, and short of a corpus listing.
MAX_INDEX_STATE_ASSETS = 50

# ---------------------------------------------------------------------------
# Argument descriptions
# ---------------------------------------------------------------------------

QUERY_DESCRIPTION = (
    "What you are looking for, in natural language. It is matched against each moment's fused "
    "caption and transcript text, so describe the moment the way a caption would describe it "
    '("a player in a white jersey releases a jump shot") rather than as bare keywords or as a query '
    "language. Always required: this tool has no identifier-plus-timecode fallback. A sentence or "
    "two is the useful length; pasting a whole document in is rejected rather than truncated, since "
    "it would be embedded as one averaged point that matches nothing in particular."
)
CONTENT_ID_DESCRIPTION = (
    "The asset's content id: the `source.source_id` that media-processing reports for the source "
    "media on every result, probe_video included, such as sha256:<64 hex digits>. It is the same "
    "value as `content_id` on every moment this server returns. Copy it verbatim, prefix included, "
    "from either: from probe_video when you hold the media but not the id, or from an earlier "
    "result of this server. Never compose it from a checksum, filename, title, URI or timecode; no "
    "tool here converts one into it, and a well-formed but wrong value returns an empty result "
    "rather than an error."
)
SEARCH_CONTENT_ID_DESCRIPTION = (
    "Optional. Restrict the search to this one asset; omit it to search every asset in the tenant. "
    "When given it must be copied verbatim: the `source.source_id` media-processing reports for "
    "the media (probe_video reports it), or the content_id of an earlier result of this server, "
    "never a filename or URI."
)
EVIDENCE_CHUNK_ID_DESCRIPTION = (
    "One moment's key within its asset, unique per (content_id, chunk_id). Passing it selects "
    "single-moment mode: exactly that moment, with its underlying caption, detected-object and "
    "transcript text resolved. Treat it as opaque and copy it verbatim from a `search` result: it "
    "is derived from the upstream identity of the frame, event, or transcript segment the moment was "
    "indexed from, not from its timestamp, so a key you build yourself will silently match nothing. "
    "Omit it and pass from_ns/to_ns instead to list the moments covering a "
    "time window, which is how you find these keys when you do not have one. Pass either this or "
    "from_ns/to_ns, never both and never neither."
)
OPTIONAL_CHUNK_ID_DESCRIPTION = (
    "Optional. Report only this one moment of the asset; omit it to report every moment. Requires "
    "content_id. Must be a key copied verbatim from an earlier result, never constructed from a "
    "timestamp."
)
INDEX_STATE_CONTENT_ID_DESCRIPTION = (
    "The asset to report on: its content id, the `source.source_id` media-processing reports for "
    "the source media, copied verbatim from probe_video when the asset may not be indexed yet, or "
    "from an earlier result of this server. A well-formed but wrong value reports zero moments "
    "rather than an error. Pass this, job_id, or both."
)
INDEX_STATE_JOB_ID_DESCRIPTION = (
    "The job identifier your runtime gave the indexing work, exactly as it was passed to "
    "index_chunk. Reports what that job's index_chunk calls did and, without a content_id, the "
    f"state of each asset whose moments it wrote, up to {MAX_INDEX_STATE_ASSETS}. Pass this, "
    "content_id, or both."
)
FROM_NS_DESCRIPTION = (
    "Start of a time window, in nanoseconds from the start of the asset's own timeline - 0 is its "
    "first frame and 1 second is 1_000_000_000, so 42s is 42000000000 and 1:30 is 90000000000. "
    "Inclusive. Passing this and to_ns selects time-window mode, which lists every moment overlapping "
    "the window in time order instead of resolving one. Seconds or milliseconds passed here by mistake "
    "are still valid numbers and simply match nothing. Requires to_ns, and cannot be combined with "
    "chunk_id."
)
TO_NS_DESCRIPTION = (
    "End of the time window, in nanoseconds from the start of the asset's own timeline, exclusive. "
    "A moment is included when it overlaps [from_ns, to_ns) at all, not only when it fits entirely "
    "inside. Should be greater than from_ns; 1 second is 1_000_000_000. Requires from_ns."
)
WINDOW_LIMIT_DESCRIPTION = (
    "Time-window mode only: how many moments to return, at most. A window is not ranked, so this is "
    "a page size and not a top-N - the moments it drops are the later ones in the window, not the "
    "less relevant ones. Defaults to 50, which is already more moments than an answer usually cites; "
    "raise it only when you have read the first page and need more of the same window. Cannot be "
    "combined with chunk_id, which addresses exactly one moment."
)
WINDOW_OFFSET_DESCRIPTION = (
    "Time-window mode only: how many moments at the start of the window to skip before returning "
    "any, for reading a long window one page at a time. The order is by start time, so page two of a "
    "window is offset=limit. Narrowing from_ns/to_ns is usually the better move: it asks the index "
    "for less work rather than the same work minus a prefix. Cannot be combined with chunk_id."
)
TENANT_DESCRIPTION = (
    "Which partition of the index to use. This is deployment configuration, not a search filter. "
    "Omit it unless an operator or the caller explicitly named a tenant: an omitted tenant is the "
    "deployment's own tenant. A tenant nobody indexed into returns an empty result with no error, "
    "so never try tenant names to find out what exists."
)
ALLOWED_CLASSIFICATIONS_DESCRIPTION = (
    "Which classifications to return: a moment is kept only when its asset's classification is in "
    "this list. Omit it to get the deployment's default, which is public and internal unless the "
    "operator changed it. Confidential "
    "and restricted moments are returned only when this list names them, so pass them only when you "
    "were told the caller may see them. This is a filter on what this server returns, not a check "
    "of who is asking. A moment the filter excludes looks exactly like one that does not exist."
)
TOP_N_DESCRIPTION = (
    "How many moments to return at most, best-scoring first. Ten is usually enough. A pool wider "
    "than top_n is retrieved and reranked either way: 30 moments for any top_n up to 10, then three "
    "times top_n up to a cap of 100. Raising it past 10 therefore makes the rerank call larger as "
    "well as handing you more of the tail, and every returned moment costs context."
)
SEARCH_FROM_NS_DESCRIPTION = (
    "Optional start of a time window, in nanoseconds from the start of the asset's own timeline "
    "(0 is its first frame; 1 second is 1_000_000_000). Inclusive. Narrows the query to moments "
    "overlapping [from_ns, to_ns) instead of the whole asset/tenant - it does not replace query, "
    "which is always required here; to list every moment in a window with no query at all, use "
    "retrieve_evidence's from_ns/to_ns mode instead. Requires to_ns; pass both or neither."
)
SEARCH_TO_NS_DESCRIPTION = (
    "Optional end of the time window, in nanoseconds from the start of the asset's own timeline, "
    "exclusive. A moment is kept when it overlaps [from_ns, to_ns) at all, not only when it fits "
    "entirely inside. Should be greater than from_ns; 1 second is 1_000_000_000. Requires from_ns."
)
SOURCE_TYPE_DESCRIPTION = (
    '"video_frame" for a sampled frame, "video_event" for a detected event, "transcript_segment" '
    "for a standalone speech segment. Omit it to search every kind. A caption-style visual query is "
    'usually irrelevant to a "transcript_segment" moment and vice versa, so narrow to the kind your '
    "query actually describes rather than filtering by hand afterwards."
)
STRATEGY_DESCRIPTION = (
    'How to retrieve; leave it at "hybrid" almost always. "hybrid" fuses dense embedding search '
    "with sparse keyword full-text search by Reciprocal Rank Fusion, so exact-match terms (names, "
    "ids, jersey numbers) are not missed by embeddings alone, and each returned moment reports "
    "under matched_by which of the two signals found it. "
    'Choose "dense" (embedding similarity only, no keyword leg) only when matching your words '
    "literally would mislead - the query uses a word in a different sense than the captions would, "
    'e.g. "shot" as a basketball attempt versus a camera shot - since the keyword leg would '
    "otherwise pull in lexical matches that are not relevant."
)
# ---------------------------------------------------------------------------
# Write path (index_chunk) and embedding/reindex maintenance
# ---------------------------------------------------------------------------

BUNDLES_DESCRIPTION = (
    "The moments to index, one entry per moment, built from media-processing results you already "
    "collected. Every entry carries `source` (the result's own source block: `source_id`, `uri`, "
    "`sha256`, `size_bytes`, plus `duration_ns` from probe_video when you probed the asset) and "
    "`execution` (the execution block of the result its moment came from), plus exactly one of three "
    "moments. A `frame` is one sample_frames frame, with that call's `execution`; add `detect_objects` "
    "and `frame_caption` when you have them. An `event` is one detect_video_events event, with that "
    "call's `execution` and `profile`; add `event_caption` and `detect_objects` for its `thumbnail`, "
    "which the event must carry for either to apply. A `transcript_segment` is one transcribe_audio "
    "segment, with that call's `execution` and its `audio_artifact`, which must be the artifact the "
    "segment cites. A caption_image or detect_objects result covers a batch of images, so attach to "
    "each moment a copy holding only its own image's entries: the observations whose "
    "`frame_artifact` is that image, the `data.images` entry whose `artifact_uri` is that image, and "
    "the `artifacts` its detections' `crop_artifact_id`s name, every other field kept as returned. An "
    "entry carrying another image's entries fails, and one whose caption or detection failed or was "
    "cancelled upstream, including any one caption observation of its own image, fails that entry "
    "as upstream_failed. Speech is indexed only as transcript_segment entries; a whole "
    "`transcript` is not "
    "accepted on a frame or event. Each entry is validated on its own: an unknown field, a value past "
    "an upstream bound, an unsupported tool contract version, a range ending past the asset's known "
    f"duration, or an entry over {MAX_BUNDLE_BYTES // 1024} KiB as compact UTF-8 JSON fails that entry "
    "alone, and so does a `classification` on an entry, since the call's classification applies to "
    "every one. A segment whose reported language is not accepted is skipped with the language named. "
    f"Send an asset's moments in calls of up to {MAX_BUNDLES_PER_CALL} entries, passing the same "
    "job_id on each: the server refuses a request body over 4 MiB before reading any entry, and this "
    "ceiling with the per-entry limit is what keeps every call under it. Indexing a moment again "
    "replaces it, including every caption and detection beneath it, so repeating moments an earlier "
    "call wrote is safe and leaves only the newer derivation."
)
INDEX_CLASSIFICATION_DESCRIPTION = (
    "The classification of the asset these moments come from, which search and retrieve_evidence "
    "later filter on. Required: pass the one you were given for this media, and never guess one. It "
    "belongs to the asset, so it applies to every moment in this call. Indexing never changes the "
    "classification an asset was first indexed with: an entry whose asset is already stored with a "
    "different one comes back failed, with both named in its reason, and nothing about it changes."
)
JOB_ID_DESCRIPTION = (
    "Optional. The job identifier your runtime assigned to the work this call is part of, recorded "
    "beside every moment it writes and on this call's indexing record so the work can be traced "
    "later. Pass the one you were given unchanged, and the same one on every call of that job; this "
    "server never makes one up. Omit it when you were given none."
)
READ_JOB_ID_DESCRIPTION = (
    "Optional. The job identifier your runtime assigned to the work this call is part of, recorded "
    "with this call's trace so what it was shown can be traced later. Pass the one you were given "
    "unchanged; this server never makes one up. Omit it when you were given none."
)
DELETE_SOURCE_TYPE_DESCRIPTION = (
    'Optional. Delete only this kind of moment: "video_frame", "video_event" or '
    '"transcript_segment". The asset itself, its classification and its other moments stay. Use '
    '"transcript_segment" to retire a superseded transcription before indexing its replacement. Omit '
    "it to delete the whole asset from the index."
)
DELETE_JOB_ID_DESCRIPTION = (
    "Optional. The job identifier your runtime assigned to the work this call is part of, recorded "
    "on this deletion's audit record so it can be traced later. Pass the one you were given "
    "unchanged; this server never makes one up. Omit it when you were given none."
)
EMBED_JOB_ID_DESCRIPTION = (
    "Optional. The job identifier your runtime assigned to the work this call is part of, recorded "
    "on this call's audit record so the model call can be traced later. Pass the one you were given "
    "unchanged; this server never makes one up. Omit it when you were given none."
)
EMBED_TEXT_DESCRIPTION = (
    "The text to turn into an embedding vector. Text beyond the embedding model's input limit is "
    "shortened to fit, so pass one moment's or one query's worth of text rather than a whole "
    "document; text over 20000 characters is rejected outright rather than truncated."
)
INCLUDE_VECTOR_DESCRIPTION = (
    "Whether to return the vector's numbers themselves. Defaults to false, which reports only the "
    "model, the dimension and whether the text was truncated - all you need to confirm this "
    "deployment's embedding configuration, and what this tool is for. Set it to true "
    "only when you are going to compute with the numbers, such as comparing two texts by cosine "
    "similarity yourself: several hundred floats is a large payload to read and there is nothing to "
    "interpret in them by eye."
)
REINDEX_MODEL_DESCRIPTION = (
    "Which embedding model to re-embed onto. Omit it: the only accepted value is the tenant's "
    "embedding model, the one get_index_state reports as embedding_model, and any other name is "
    "rejected rather than recorded against vectors that model did not produce. To change the "
    "tenant's embedding model, use select_embedding_model on an empty index instead."
)
SEARCH_MODEL_ID_DESCRIPTION = (
    "Optional. The reranker model that reorders the retrieved moments, such as "
    '"BAAI/bge-reranker-base" or "BAAI/bge-reranker-v2-m3". This is NOT the embedding model: the '
    "query is always embedded with the tenant's embedding model. Omit it to use the deployment's "
    "default reranker. A model this deployment does not offer is rejected with the list it does."
)
SELECT_EMBEDDING_MODEL_ID_DESCRIPTION = (
    "The embedding model that will embed every moment indexed into this tenant and every query "
    'searched in it, such as "BAAI/bge-m3". This is NOT a reranker. A model this deployment does '
    "not offer is rejected with the list it does."
)
INDEX_MODEL_ID_DESCRIPTION = (
    "Optional. The embedding model you expect this tenant to embed with, as chosen with "
    "select_embedding_model. When given and it differs from the tenant's embedding model, the call "
    "is refused before anything is written, so content is never embedded with a model the pipeline "
    "did not choose. Omit it to embed with whatever the tenant's model is."
)
SELECT_JOB_ID_DESCRIPTION = (
    "Optional. The job identifier your runtime assigned to the work this call is part of, recorded "
    "with the selection so it can be traced later. Pass the one you were given unchanged; this "
    "server never makes one up. Omit it when you were given none."
)
CLEAR_TENANT_DESCRIPTION = (
    "The tenant whose whole index to delete. Required, with no default, so a clear always names "
    "the partition it destroys."
)
CONFIRM_TENANT_DESCRIPTION = (
    "The same tenant name again, exactly. The call is refused unless it equals tenant, so a clear "
    "cannot happen from one mistyped or defaulted argument."
)
CLEAR_JOB_ID_DESCRIPTION = (
    "Optional. The job identifier your runtime assigned to the work this call is part of, recorded "
    "on this clear's audit record so it can be traced later. Pass the one you were given "
    "unchanged; this server never makes one up. Omit it when you were given none."
)
REINDEX_JOB_ID_DESCRIPTION = (
    "Optional. The job identifier your runtime assigned to the work this call is part of, recorded "
    "on this call's own record and on the re-embedding run it opens, so the work can be traced "
    "later. A call that continues a run already open is recorded under your job, but the run keeps "
    "the job that opened it, which the result names. Pass the one you were given unchanged; this "
    "server never makes one up. Omit it when you were given none."
)
REINDEX_LIMIT_DESCRIPTION = (
    "How many rows to process in this call. The work runs synchronously inside the call, so this is "
    "what keeps it from exceeding the request timeout on a large index. When the result's status is "
    '"running" there is more left: call again to continue.'
)

# ---------------------------------------------------------------------------
# index_chunk bundles: one moment and the media-processing results it was derived from
#
# The upstream shapes are search's mirror of media-processing's models (upstream.py). These variants
# are search's own: which results travel together for one moment.
# ---------------------------------------------------------------------------


class AdvertisedAs:
    """Publish a type's JSON schema for an argument that is still received as plain objects."""

    def __init__(self, advertised: Any):
        self._core_schema = TypeAdapter(advertised).core_schema

    def __get_pydantic_json_schema__(self, _core_schema, handler):
        return handler(self._core_schema)


# FastMCP prunes `additionalProperties: false` from every advertised input schema, so a closed bundle
# also states `unevaluatedProperties: false`, which survives and says the same to a caller.
_CLOSED = ConfigDict(extra="forbid", json_schema_extra={"unevaluatedProperties": False})


# What Postgres refuses, refused here instead. A value the database would reject only fails after
# the call has paid for an embedding and a connection, and then as the driver's own message, so the
# argument contract states these limits and the call fails before any of that.
INT64_MAX = 2**63 - 1


class BundleSource(BaseModel):
    """The source block of the result a moment came from, with the asset's probed duration."""

    model_config = _CLOSED

    uri: str = Field(description="The source as workspace://inputs/<name>, from the result's source.")
    source_id: str = Field(
        description=(
            "The result's source.source_id, copied unchanged. It becomes the content_id every "
            "moment of this asset is returned under."
        )
    )
    sha256: str = Field(description="The result's source.sha256, copied unchanged.")
    size_bytes: int = Field(
        ge=0,
        le=INT64_MAX,
        description="The result's source.size_bytes, copied unchanged.",
    )
    duration_ns: int | None = Field(
        default=None,
        gt=0,
        le=INT64_MAX,
        description=(
            "The asset's duration in nanoseconds from probe_video, when you probed it. Recorded with "
            "the asset, and a moment whose range ends past it by more than the deployment's "
            "tolerance is refused."
        ),
    )


class _BundleBase(BaseModel):
    model_config = _CLOSED

    source: BundleSource = Field(description="Which asset this moment belongs to.")


class FrameBundle(_BundleBase):
    """One sampled frame and what was derived from its image."""

    frame: upstream.SampledFrame = Field(description="One frame from sample_frames' data.frames.")
    execution: upstream.ExecutionRef = Field(
        description="The execution block of the sample_frames result this frame came from."
    )
    frame_caption: upstream.CaptionImageResult | None = Field(
        default=None,
        description=(
            "The caption_image result that covers this frame's artifact, holding only the "
            "observations of this frame's own image."
        ),
    )
    detect_objects: upstream.DetectObjectsResult | None = Field(
        default=None,
        description=(
            "The detect_objects result that covers this frame's artifact, holding only this frame's "
            "own image entry and the crops its detections name."
        ),
    )


class EventBundle(_BundleBase):
    """One detected video event and what was derived from its thumbnail."""

    event: upstream.VideoEvent = Field(description="One event from detect_video_events' data.events.")
    execution: upstream.ExecutionRef = Field(
        description="The execution block of the detect_video_events result this event came from."
    )
    profile: upstream.AnalysisProfileLineage | None = Field(
        default=None,
        description="The profile block of the detect_video_events result this event came from.",
    )
    event_caption: upstream.CaptionImageResult | None = Field(
        default=None,
        description=(
            "The caption_image result that covers this event's thumbnail, holding only the "
            "observations of the thumbnail."
        ),
    )
    detect_objects: upstream.DetectObjectsResult | None = Field(
        default=None,
        description=(
            "The detect_objects result that covers this event's thumbnail, holding only the "
            "thumbnail's image entry and the crops its detections name."
        ),
    )


class TranscriptSegmentBundle(_BundleBase):
    """One transcribed speech segment, indexed on its own time span."""

    transcript_segment: upstream.TranscriptSegment = Field(
        description="One segment from transcribe_audio's data.segments."
    )
    audio_artifact: upstream.ArtifactRef = Field(
        description=("The transcribe_audio result's audio_artifact: the artifact this segment's evidence cites.")
    )
    execution: upstream.ExternalExecutionLineage = Field(
        description="The execution block of the transcribe_audio result this segment came from."
    )


BUNDLE_VARIANTS: dict[str, type[_BundleBase]] = {
    "frame": FrameBundle,
    "event": EventBundle,
    "transcript_segment": TranscriptSegmentBundle,
}
Bundle = FrameBundle | EventBundle | TranscriptSegmentBundle

# The advertised input schema is derived from the handler signature, so a description has to be
# attached to the parameter; one on a result model never reaches a caller.


def _reject_nul(value: str | None) -> str | None:
    """A text column cannot hold U+0000, so a string carrying one never reaches a statement."""
    if value is not None and "\x00" in value:
        raise ValueError("must not contain a NUL (U+0000) character")
    return value


NO_NUL = AfterValidator(_reject_nul)

# Upper bounds on every argument that decides how much work one call performs. They are the only
# thing that bounds the two write tools, which run their work synchronously and report per-item
# outcomes, so aborting one on a wall clock would throw away the report of what it had already
# committed. On the read tools they keep a single request's cost predictable.
QueryArg = Annotated[
    str,
    Field(min_length=1, max_length=MAX_QUERY_LENGTH, description=QUERY_DESCRIPTION),
    NO_NUL,
]
ContentIdArg = Annotated[str, Field(min_length=1, description=CONTENT_ID_DESCRIPTION), NO_NUL]
SearchContentIdArg = Annotated[str | None, Field(description=SEARCH_CONTENT_ID_DESCRIPTION), NO_NUL]
# All three optional because retrieve_evidence takes either chunk_id or from_ns+to_ns; which
# combination is legal is enforced in the handler, since a schema cannot express "exactly one of".
EvidenceChunkIdArg = Annotated[str | None, Field(description=EVIDENCE_CHUNK_ID_DESCRIPTION), NO_NUL]
FromNsArg = Annotated[int | None, Field(ge=0, le=INT64_MAX, description=FROM_NS_DESCRIPTION)]
ToNsArg = Annotated[int | None, Field(ge=0, le=INT64_MAX, description=TO_NS_DESCRIPTION)]
WindowLimitArg = Annotated[int | None, Field(ge=1, le=200, description=WINDOW_LIMIT_DESCRIPTION)]
WindowOffsetArg = Annotated[int | None, Field(ge=0, le=INT64_MAX, description=WINDOW_OFFSET_DESCRIPTION)]
OptionalChunkIdArg = Annotated[str | None, Field(description=OPTIONAL_CHUNK_ID_DESCRIPTION), NO_NUL]
IndexStateContentIdArg = Annotated[
    str | None,
    Field(min_length=1, description=INDEX_STATE_CONTENT_ID_DESCRIPTION),
    NO_NUL,
]
IndexStateJobIdArg = Annotated[
    str | None,
    Field(min_length=1, max_length=MAX_JOB_ID_LENGTH, description=INDEX_STATE_JOB_ID_DESCRIPTION),
    NO_NUL,
]
ReadJobIdArg = Annotated[
    str | None,
    Field(min_length=1, max_length=MAX_JOB_ID_LENGTH, description=READ_JOB_ID_DESCRIPTION),
    NO_NUL,
]
TenantArg = Annotated[str | None, Field(min_length=1, description=TENANT_DESCRIPTION), NO_NUL]
AllowedClassificationsArg = Annotated[
    list[Classification] | None,
    Field(min_length=1, description=ALLOWED_CLASSIFICATIONS_DESCRIPTION),
]
TopNArg = Annotated[int, Field(ge=1, le=100, description=TOP_N_DESCRIPTION)]
StrategyArg = Annotated[Literal["dense", "hybrid"], Field(description=STRATEGY_DESCRIPTION)]
SearchFromNsArg = Annotated[int | None, Field(ge=0, le=INT64_MAX, description=SEARCH_FROM_NS_DESCRIPTION)]
SearchToNsArg = Annotated[int | None, Field(ge=0, le=INT64_MAX, description=SEARCH_TO_NS_DESCRIPTION)]
SourceTypeArg = Annotated[
    Literal["video_frame", "video_event", "transcript_segment"] | None,
    Field(description=SOURCE_TYPE_DESCRIPTION),
]

# Advertised as the typed bundle union below but received as any JSON value, not even required to be
# an object: the handler validates each bundle on its own, so one invalid bundle fails alone instead
# of the schema refusing the call.
BundlesArg = Annotated[
    list[Annotated[Any, AdvertisedAs(Bundle)]],
    Field(min_length=1, max_length=MAX_BUNDLES_PER_CALL, description=BUNDLES_DESCRIPTION),
]
JobIdArg = Annotated[
    str | None,
    Field(min_length=1, max_length=MAX_JOB_ID_LENGTH, description=JOB_ID_DESCRIPTION),
    NO_NUL,
]
IndexClassificationArg = Annotated[Classification, Field(description=INDEX_CLASSIFICATION_DESCRIPTION)]
DeleteSourceTypeArg = Annotated[
    Literal["video_frame", "video_event", "transcript_segment"] | None,
    Field(description=DELETE_SOURCE_TYPE_DESCRIPTION),
]
DeleteJobIdArg = Annotated[
    str | None,
    Field(min_length=1, max_length=MAX_JOB_ID_LENGTH, description=DELETE_JOB_ID_DESCRIPTION),
    NO_NUL,
]
EmbedTextArg = Annotated[
    str,
    Field(min_length=1, max_length=MAX_EMBED_TEXT_LENGTH, description=EMBED_TEXT_DESCRIPTION),
    NO_NUL,
]
IncludeVectorArg = Annotated[bool, Field(description=INCLUDE_VECTOR_DESCRIPTION)]
EmbedJobIdArg = Annotated[
    str | None,
    Field(min_length=1, max_length=MAX_JOB_ID_LENGTH, description=EMBED_JOB_ID_DESCRIPTION),
    NO_NUL,
]
MAX_MODEL_ID_LENGTH = 256
ReindexModelArg = Annotated[
    str | None,
    Field(max_length=MAX_MODEL_ID_LENGTH, description=REINDEX_MODEL_DESCRIPTION),
    NO_NUL,
]
SearchModelIdArg = Annotated[
    str | None,
    Field(min_length=1, max_length=MAX_MODEL_ID_LENGTH, description=SEARCH_MODEL_ID_DESCRIPTION),
    NO_NUL,
]
SelectEmbeddingModelIdArg = Annotated[
    str,
    Field(min_length=1, max_length=MAX_MODEL_ID_LENGTH, description=SELECT_EMBEDDING_MODEL_ID_DESCRIPTION),
    NO_NUL,
]
IndexModelIdArg = Annotated[
    str | None,
    Field(min_length=1, max_length=MAX_MODEL_ID_LENGTH, description=INDEX_MODEL_ID_DESCRIPTION),
    NO_NUL,
]
SelectJobIdArg = Annotated[
    str | None,
    Field(min_length=1, max_length=MAX_JOB_ID_LENGTH, description=SELECT_JOB_ID_DESCRIPTION),
    NO_NUL,
]
ClearTenantArg = Annotated[str, Field(min_length=1, description=CLEAR_TENANT_DESCRIPTION), NO_NUL]
ConfirmTenantArg = Annotated[str, Field(min_length=1, description=CONFIRM_TENANT_DESCRIPTION), NO_NUL]
ClearJobIdArg = Annotated[
    str | None,
    Field(min_length=1, max_length=MAX_JOB_ID_LENGTH, description=CLEAR_JOB_ID_DESCRIPTION),
    NO_NUL,
]
ReindexJobIdArg = Annotated[
    str | None,
    Field(min_length=1, max_length=MAX_JOB_ID_LENGTH, description=REINDEX_JOB_ID_DESCRIPTION),
    NO_NUL,
]
ReindexLimitArg = Annotated[int, Field(ge=1, le=MAX_REINDEX_LIMIT, description=REINDEX_LIMIT_DESCRIPTION)]

# Result models exist to publish a real outputSchema: FastMCP derives one from the return
# annotation, and a bare `dict` publishes `{"type": "object"}`, which names no fields for a model
# chaining one tool into the next.
#
# Every model here is a closed allow-list (extra="forbid"): a field reaches a caller only by being
# declared and described. Index rows carry columns a caller cannot act on - the internal primary
# key, embedding bookkeeping, per-leg retrieval scores - and forbidding extras makes wire.py's
# projection the only way onto the wire, so a new storage column cannot leak into a payload a model
# then has to reason about. Anything an operator needs to diagnose goes to search_trace instead.


class OmitNullFields(BaseModel):
    """A result whose null fields are dropped from the payload instead of being sent explicitly.

    A null carries information only where its absence would be ambiguous. Everywhere else it is a key
    a reader has to scan and rule out, and a model reading a long list of them is being given
    something to explain rather than something to use. Subclasses name the exceptions in
    always_present: fields whose null is itself the answer and therefore has to stay visible. The
    advertised schema still declares every field either way, so the contract stays complete.

    Which results inherit this is a rule, not a preference. A shape a caller reads once per item - per
    moment, per bundle - omits its nulls, because there a redundant key is paid for on every element of
    a list that can be arbitrarily long. A shape read once per call keeps its nulls: the saving is a
    handful of keys, and on the diagnostic tools an explicit null is frequently the answer being asked
    for. Every result model that keeps its nulls is therefore listed with its reason in the contract
    test that enforces this, so neither side of the rule can be joined by accident.
    """

    always_present: ClassVar[frozenset[str]] = frozenset()

    @model_serializer(mode="wrap")
    def _omit_nulls(self, handler):
        return {key: value for key, value in handler(self).items() if value is not None or key in self.always_present}


SourceType = Literal["video_frame", "video_event", "transcript_segment"]
Modality = Literal["visual", "speech"]


class AccessPolicy(BaseModel):
    """Which filter let this moment through. It describes the filter this server applied to the call;
    it is not a statement that the caller is authorized to see the moment."""

    model_config = ConfigDict(extra="forbid")

    tenant: str = Field(description="The index partition the moment was read from.")
    classification: Classification = Field(
        description=("The classification of the asset this moment belongs to, recorded when it was indexed.")
    )
    admitted_by: Literal["caller", "default"] = Field(
        description=(
            '"caller" when the allowed_classifications you passed admitted this classification, '
            '"default" when you passed none and the deployment\'s default list admitted it. Either '
            "way this is a filter on what was returned, not a check of who is asking."
        )
    )


class Chunk(OmitNullFields):
    """One indexed moment of video or audio: the fused caption text for one time span of one asset,
    as returned by search.

    A frame or event moment's text describes what is visible in it and carries no speech. Spoken
    words are indexed as their own transcript_segment moments, on their own time spans.

    The individual caption observations behind the fused text, the detected objects with their
    boxes, the source URI, and the artifact references are deliberately not inlined here - resolve
    the moment with retrieve_evidence to get them.
    """

    model_config = ConfigDict(extra="forbid")

    content_id: str = Field(
        description=(
            "The asset this moment belongs to, as the media-processing source_id of its source "
            "media. Pass it back verbatim to retrieve_evidence or get_index_state."
        )
    )
    chunk_id: str = Field(
        description=(
            "This moment's opaque key within the asset. Pass it back verbatim to retrieve_evidence; "
            "never construct, edit or arithmetically derive one."
        )
    )
    timecode: str | None = Field(
        default=None,
        description=(
            "This moment's span as HH:MM:SS.mmm-HH:MM:SS.mmm on the asset's own timeline, already "
            "converted. Quote this to a user rather than doing the nanosecond arithmetic yourself. "
            "Null when the moment has no recorded time span."
        ),
    )
    start_ns: int | None = Field(
        default=None,
        description=(
            "Where this moment starts, in nanoseconds from the start of the asset's timeline "
            "(1 second is 1_000_000_000). Pass it back as retrieve_evidence's from_ns; use timecode "
            "when quoting the moment to a user."
        ),
    )
    end_ns: int | None = Field(
        default=None,
        description=("Where this moment ends, in nanoseconds from the start of the asset's timeline, exclusive."),
    )
    fused_caption: str = Field(
        description=(
            "This moment's searchable text: its frame and region captions plus the labels of any "
            "objects detected in it, fused into one description. This is the text the query was "
            "matched and reranked against. Speech is not part of it: a spoken line is indexed as "
            'its own transcript_segment moment, so pass source_type="transcript_segment" to search '
            "what was said. Captions are one or two factual sentences about what is salient, so an "
            "object present but not salient may appear only as a detected label, and something "
            "neither captioned nor detected will not appear at all - which is why a search can miss "
            "content that is genuinely on screen."
        )
    )
    source_type: SourceType = Field(
        description=(
            "What kind of moment this is: a sampled video frame, a detected video event, or an audio "
            "transcript segment."
        ),
    )
    modality: Modality = Field(
        description=(
            '"speech" for a transcript segment, whose text is what was said; "visual" for a frame or '
            "event moment, whose text describes what is on screen."
        ),
    )
    matched_by: Literal["semantic", "keyword", "both"] = Field(
        description=(
            'Which retrieval signal found this moment. "semantic" means embedding similarity to your '
            'phrasing, "keyword" means a literal full-text match on your words, "both" means the two '
            "agreed, which is the strongest evidence the moment is genuinely about what you asked. "
            '"keyword" alone on a conceptual query often means a word matched in a different sense '
            "than you meant, so read that moment's caption before relying on it. Always "
            '"semantic" under the dense strategy, which runs no keyword leg.'
        ),
    )
    access_policy: AccessPolicy = Field(
        description="The tenant and classification this moment was read under, and which filter admitted it."
    )


class RankedChunk(Chunk):
    """One moment as search returns it: the moment, plus the cross-encoder's score for it. Every
    search reranks, so this - not Chunk - is what a search result contains."""

    always_present: ClassVar[frozenset[str]] = frozenset({"rerank_score"})

    retrieval_score: float = Field(
        description=(
            "The score retrieval ranked this moment by before reranking: the fused Reciprocal Rank "
            "Fusion score under the hybrid strategy, cosine similarity under the dense one. Higher is "
            "better. Comparable only against the other retrieval_scores in this one response, never "
            "across calls or strategies, and not a percentage or a confidence. When rerank_score is "
            "null the results are in this score's order."
        ),
    )
    rerank_score: float | None = Field(
        default=None,
        description=(
            "The cross-encoder's relevance score for this moment against the query; higher is "
            "better, and this is what the returned order is sorted by. Null means this moment was "
            "NOT reranked - the reranker was unavailable, so the order fell back to retrieval's own "
            "score - so when it is null, do not describe the results as reranked."
        ),
    )
    duplicate_count: int = Field(
        default=1,
        description=(
            "How many near-duplicate moments this entry represents - moments of one asset and one "
            "source_type with byte-identical fused_caption, in time order each touching or "
            "overlapping the run so far, or for video frames starting no more than 2 seconds after "
            "its latest end: the shape one continuous shot's repeatedly-sampled frames take. 1 "
            "means no duplicates were collapsed into it. When greater than 1, start_ns/end_ns "
            "cover the whole merged span, not just this representative's own instant, and for "
            "frames that span can include stretches no collapsed moment describes; cite or "
            "range-query it as the shot's extent, not as evidence that every instant in it matches."
        ),
    )


class SearchResult(BaseModel):
    """What search returns: the ranked moments, and which model ranked them."""

    model_config = ConfigDict(extra="forbid")

    chunks: list[RankedChunk] = Field(
        description=(
            "The best-matching moments, best first, already reranked. An empty list means nothing "
            "matched under these arguments; it is not an error and is not evidence that the content "
            "does not exist."
        )
    )
    reranker_model: str | None = Field(
        default=None,
        description=(
            "Which model produced every chunk's rerank_score in this response. Null exactly when "
            "every rerank_score is null - reranking did not happen for this call."
        ),
    )
    embedding_model: str = Field(
        description=(
            "Which embedding model embedded the query: the tenant's, the one every moment searched was embedded with."
        ),
    )


class Observation(OmitNullFields):
    """One underlying piece of text behind a moment: a caption, a detected-object caption, or a
    spoken line overlapping the moment's time span.

    One flat shape covers all three kinds, so most entries leave most fields unset. A caption has no
    box and a detection has no time span of its own, so every entry drops the fields its own kind
    does not have.
    """

    model_config = ConfigDict(extra="forbid")

    modality: str = Field(
        description=(
            "What produced this text: a whole-frame or region caption, a detected-object caption, or "
            "a transcript line that overlaps this moment's time span."
        )
    )
    content: str = Field(description="The text itself, quotable as evidence for a claim about this moment.")
    confidence: float | None = Field(
        default=None,
        description=("The producing model's confidence, when it reported one; null otherwise, never guessed."),
    )
    start_ns: int | None = Field(
        default=None,
        description=(
            "Where this observation starts on the asset's timeline, in nanoseconds. Omitted when it "
            "is not time-bounded on its own, which is the usual case for a detection."
        ),
    )
    end_ns: int | None = Field(
        default=None,
        description=(
            "Where this observation ends on the asset's timeline, in nanoseconds, exclusive. Omitted "
            "when it is not time-bounded on its own."
        ),
    )
    box: dict[str, float] | None = Field(
        default=None,
        description=(
            "Where this detection is in its frame, as normalized x_min/y_min/x_max/y_max fractions "
            "of the frame's width and height. Present only when modality is detection."
        ),
    )
    crop_uri: str | None = Field(
        default=None,
        description=(
            "A reference to the cropped image of this one detection, when the detector saved one. "
            "Present only when modality is detection and a crop exists; the whole frame this "
            "detection sits in is the moment's own frame_uri. A reference, not retrievable bytes."
        ),
    )


class ArtifactRef(OmitNullFields):
    """A reference to one artifact behind a moment: what it is and where it lives, nothing more."""

    model_config = ConfigDict(extra="forbid")

    kind: str | None = Field(
        default=None,
        description=(
            'What the artifact is: "thumbnail", or "audio" for the extracted track a transcript came '
            "from. The sampled frame and each detection's crop are not listed here: "
            "they are already reported where they are usable, as the moment's frame_uri and as the "
            "crop_uri on the detection they belong to, which is what keeps a crop tied to its label."
        ),
    )
    uri: str | None = Field(
        default=None,
        description=(
            "Where the artifact lives, such as a workspace URI. Cite it as provenance; this server "
            "serves no bytes, so it cannot be fetched from here."
        ),
    )


class Evidence(OmitNullFields):
    """One moment with its provenance: which asset and time span it came from, its artifact
    references, its fused text, and - in single-moment mode only - the individual caption, detection
    and transcript text underlying it.

    Every entry grants references and text only: this server returns no media bytes for any
    classification, so a moment can be cited but its clip cannot be supplied.
    """

    model_config = ConfigDict(extra="forbid")
    always_present: ClassVar[frozenset[str]] = frozenset({"observations"})

    content_id: str = Field(
        description=("The asset this moment came from, as the media-processing source_id of its source media.")
    )
    chunk_id: str = Field(description="The moment that was resolved, echoed back verbatim.")
    timecode: str | None = Field(
        default=None,
        description=(
            "This moment's span as HH:MM:SS.mmm-HH:MM:SS.mmm on the asset's own timeline, already "
            "converted. This is the timecode to cite alongside a quote from fused_text or an "
            "observation. Null when the moment has no recorded time span."
        ),
    )
    start_ns: int | None = Field(
        default=None,
        description=(
            "Where this moment starts, in nanoseconds from the start of the asset's timeline. Use it "
            "to build a further from_ns/to_ns window; use timecode when citing the moment."
        ),
    )
    end_ns: int | None = Field(
        default=None,
        description=("Where this moment ends, in nanoseconds from the start of the asset's timeline, exclusive."),
    )
    fused_text: str = Field(
        description=(
            "This moment's fused caption text - the same value search reports under the name "
            "`fused_caption`. For a frame or event moment this is visual description only; speech "
            "overlapping it is reported as a transcript_segment entry in observations, not here."
        )
    )
    discontinuity: bool = Field(
        description=(
            "True when media-processing measured a break in the source timeline inside this moment's "
            "span, such as a gap or a timestamp jump, so its timecode may not map evenly onto the "
            "media. Quote the timecode with that caveat."
        ),
    )
    source_type: SourceType = Field(
        description=(
            "What kind of moment this is: a sampled video frame, a detected video event, or an audio "
            "transcript segment. The same value search reports for this moment."
        ),
    )
    modality: Modality = Field(
        description=(
            '"speech" for a transcript segment, whose text is what was said; "visual" for a frame or '
            "event moment, whose text describes what is on screen. This is the moment's own "
            "modality, the same value search reports; each observation's modality names what "
            "produced that one text instead."
        ),
    )
    access_policy: AccessPolicy = Field(
        description="The tenant and classification this moment was read under, and which filter admitted it."
    )
    source_uri: str | None = Field(
        default=None,
        description=(
            "Where the source media lives, such as a workspace URI. Cite this as the provenance of a "
            "claim; it is a reference, not a download from this server."
        ),
    )
    frame_uri: str | None = Field(
        default=None,
        description=(
            "A reference to the frame image this moment was derived from, when it has one. Reported "
            "once here rather than repeated on each detection found in it. Null for a moment with no "
            "frame, such as a transcript segment."
        ),
    )
    artifacts: list[ArtifactRef] = Field(
        default_factory=list,
        description=(
            "References to the remaining artifacts behind this moment - thumbnail, audio. "
            "References only, never media bytes. The frame and the per-detection crops are not "
            "repeated here; read frame_uri and each detection's own crop_uri instead, so an empty "
            "list is the normal case for a moment whose only artifacts are its frame and crops."
        ),
    )
    observations: list[Observation] | None = Field(
        default=None,
        description=(
            "The individual texts behind this moment, one entry each: its captions and "
            "detected-object captions, plus any transcript line whose time span overlaps it. An "
            "empty list means the fused text is all that was recorded. Null means they were not "
            "looked up: that is time-window mode, which lists the moments in a range without "
            "resolving each one - call again with a single chunk_id to quote one of them."
        ),
    )


class AssetIndexState(BaseModel):
    """How much of one asset is indexed and searchable, as one summary rather than a row per moment:
    a long asset is thousands of moments, and the question this answers - can search see this
    content, and completely - is a question about the asset. Naming a chunk_id narrows the same
    summary to that one moment.

    No caption text and no relevance; this is the diagnostic view.
    """

    model_config = ConfigDict(extra="forbid")

    content_id: str = Field(description="The asset this summary describes.")
    chunk_id: str | None = Field(
        default=None,
        description=(
            "The one moment this summary was narrowed to, echoed back, or null when it covers the whole asset."
        ),
    )
    moment_count: int = Field(
        description=(
            "How many moments of this asset are present in this tenant. Zero means nothing matched: "
            "the asset was never indexed here, the tenant is wrong, or the content_id was "
            "constructed rather than copied from probe_video's source.source_id or an earlier "
            "result. Zero is not an error, and it is "
            "the signal to derive and index the asset before searching it."
        )
    )
    searchable: int = Field(
        description=(
            "How many of those moments search can actually return - their embedding is built and "
            "current. When this is below moment_count the asset is present but only partly findable, "
            "which is what to check when a search comes back emptier than expected."
        )
    )
    pending: int = Field(description="How many are waiting for a vector to be built and cannot be found yet.")
    stale: int = Field(
        description=(
            "How many reindex has marked for re-embedding and not yet re-embedded; never counted as "
            "searchable. One still carrying a superseded model's vector cannot be found by search "
            "until reindex finishes."
        )
    )
    vector_namespaces: list[str] = Field(
        default_factory=list,
        description=(
            "The embedding configurations this asset's vectors were built with, each as "
            "model@revision@dimension. Only vectors in current_vector_namespace are searchable; any "
            "other entry means part of the asset needs reindex."
        ),
    )
    index_versions: list[int] = Field(
        default_factory=list,
        description=(
            "Which revisions of this server's fusion pipeline built these moments' text. More than "
            "one means the asset was indexed across a pipeline change."
        ),
    )
    coverage: str | None = Field(
        default=None,
        description=(
            "The span of the asset's timeline these moments cover, as "
            "HH:MM:SS.mmm-HH:MM:SS.mmm. Compare it against the asset's real duration to see whether "
            "an indexing run stopped part-way: moments commit one at a time, so an asset can be "
            "present and cover only its beginning. Null when nothing is indexed."
        ),
    )
    covered_from_ns: int | None = Field(
        default=None,
        description=(
            "Start of that covered span in nanoseconds, for building a retrieve_evidence window. "
            "Null when nothing is indexed."
        ),
    )
    covered_to_ns: int | None = Field(
        default=None,
        description=("End of that covered span in nanoseconds, exclusive. Null when nothing is indexed."),
    )
    source_type_counts: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "How many moments of each kind are indexed, keyed by source_type. No "
            '"transcript_segment" entry means the asset\'s audio was never transcribed, so no query '
            "will match anything spoken however well it is phrased."
        ),
    )


class JobSummary(BaseModel):
    """What every index_chunk call of one job did, added up."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(description="The job this summary describes, echoed back.")
    calls: int = Field(
        description=(
            "How many index_chunk calls this tenant recorded under the job. Zero means none: the "
            "job never indexed here, the tenant is wrong, or the job_id differs from the one passed "
            "to index_chunk."
        )
    )
    bundles: int = Field(description="How many bundles those calls were passed in total.")
    indexed: int = Field(description="How many of those bundles were indexed.")
    skipped: int = Field(description="How many were skipped, with nothing written.")
    failed: int = Field(description="How many failed.")
    reason_codes: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "The skipped and failed bundles counted by reason_code, with the same codes index_chunk "
            "reported per bundle."
        ),
    )
    first_call_at: str | None = Field(
        default=None,
        description="When the job's first index_chunk call started, ISO 8601. Null when calls is zero.",
    )
    last_update_at: str | None = Field(
        default=None,
        description=("When the job's indexing records last changed, ISO 8601. Null when calls is zero."),
    )


class IndexState(BaseModel):
    """What get_index_state reports: the job's indexing outcome when a job_id was given, and the
    index state of each asset asked about or written by that job."""

    model_config = ConfigDict(extra="forbid")

    tenant: str = Field(description="Which partition of the index was inspected, echoed back.")
    current_vector_namespace: str = Field(
        description=(
            "The embedding configuration search queries this tenant with, as "
            "model@revision@dimension. A moment is searchable only when its vector was built in "
            "this namespace."
        )
    )
    embedding_model: str = Field(
        description=(
            "The tenant's embedding model, which embeds every moment indexed and every query "
            "searched here: the one select_embedding_model chose, or the deployment default."
        )
    )
    tenant_moment_count: int = Field(
        description=(
            "How many moments this tenant holds across every asset, in any state. Zero means the "
            "index is empty, the only state in which select_embedding_model can change the "
            "embedding model."
        )
    )
    job: JobSummary | None = Field(
        default=None, description="The job's indexing outcome; null when no job_id was given."
    )
    assets: list[AssetIndexState] = Field(
        description=(
            "One summary per asset: the content_id asked about, or, given only a job_id, each asset "
            "whose moments that job wrote, ordered by content_id. A moment indexed again under a "
            "later job counts toward that later job."
        )
    )
    assets_truncated: bool = Field(
        description=(
            f"True when the job wrote moments of more than {MAX_INDEX_STATE_ASSETS} assets and "
            "only the first were reported; ask about the rest by content_id."
        )
    )


class IndexedChunk(OmitNullFields):
    """What happened to one bundle passed to index_chunk. The asset these all belong to is reported
    once on the result rather than repeated here.

    One entry per bundle, and a call carries as many bundles as the caller derived, so each entry
    publishes only the keys its own outcome has.
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["indexed", "skipped", "failed"] = Field(
        description=(
            '"indexed" means this moment is now searchable. "skipped" means nothing was written and '
            "nothing should be retried: the moment carried no caption, detected object or transcript "
            "text to embed, the normal outcome for an uncaptioned frame, or its speech is in a "
            "language this deployment does not index. "
            '"failed" means this one moment errored while the others continued; nothing was '
            "written for it."
        )
    )
    chunk_id: str | None = Field(
        default=None,
        description=(
            "This moment's key within the asset. Copy it forward rather than composing one. Absent "
            "when the bundle failed before a key could be derived from it."
        ),
    )
    reason_code: ReasonCode | None = Field(
        default=None,
        description=(
            "Why this moment was skipped or failed, as a stable code to branch on. "
            '"no_text" and "language_not_accepted" are skips. "malformed_bundle" means the entry '
            "does not match the advertised bundle shape or carries another image's entries; fix the "
            'entry, not the call. "bundle_too_large" means the entry is over the per-entry size '
            "limit. "
            '"unsupported_tool_contract" names a media-processing version this server does not '
            'accept, "range_past_duration" a moment ending after the asset\'s known duration by more '
            "than the deployment's tolerance, "
            '"classification_mismatch" an asset already stored under another classification. '
            '"upstream_failed" means a caption or detection this moment needs failed or was '
            "cancelled in media-processing, so its text is unknown rather than empty; reason names "
            "the upstream error code and whether it is retryable. Repeat that upstream call only "
            "when it is retryable, then send the bundle again; otherwise send the bundle with only "
            "the entries that succeeded, if any remain, or else without that result, to index the "
            "moment without it. "
            '"embedding_failed" and "write_failed" are this server\'s own failures and may succeed '
            'on a retry. "embedding_model_changed" means the tenant\'s embedding model was changed '
            "while this call ran, so the vector built for this moment is no longer comparable; send "
            'it again to embed it with the new model. Absent when status is "indexed".'
        ),
    )
    reason: str | None = Field(
        default=None,
        description=(
            "Why this moment was skipped or failed, in words, beside reason_code. Absent when status "
            'is "indexed", which already says there was nothing to explain.'
        ),
    )


class IndexChunkResult(BaseModel):
    """What index_chunk wrote. Each moment commits on its own, so a run that stops part-way leaves
    the moments already written in place; repeating the call replaces each of them with its newer
    derivation rather than duplicating it."""

    model_config = ConfigDict(extra="forbid")

    indexed: int = Field(description="How many moments are now searchable.")
    skipped: int = Field(description="How many carried no text to embed. Normal in small numbers on sampled frames.")
    failed: int = Field(
        description=(
            "How many errored while the rest continued. Above zero means the asset is searchable but "
            "less completely described than the bundles you passed."
        )
    )
    content_ids: list[str] = Field(
        default_factory=list,
        description=(
            "The assets these moments belong to, as their media-processing source_ids - one if "
            "every bundle came from the same asset, which is what a call is meant to carry. These are "
            "the handles to pass to "
            "search, retrieve_evidence and get_index_state from now on. Empty when every bundle "
            "failed before its asset could be identified."
        ),
    )
    results: list[IndexedChunk] = Field(description="One entry per bundle passed in, in the same order.")


class DeletedCounts(BaseModel):
    """How many index entries of each kind one delete_content call removed."""

    model_config = ConfigDict(extra="forbid")

    assets: int = Field(
        ge=0,
        description=(
            "1 when the asset itself was removed, 0 when it was not found or when only one kind of moment was deleted."
        ),
    )
    moments: int = Field(ge=0, description="How many moments were removed.")
    artifacts: int = Field(
        ge=0,
        description=(
            "How many artifact references were removed: the frames, thumbnails, crops and audio "
            "the removed moments cited and nothing remaining cites. The media files themselves are "
            "never deleted."
        ),
    )
    observations: int = Field(ge=0, description="How many captions beneath those moments were removed.")
    detections: int = Field(ge=0, description="How many detected objects were removed.")
    events: int = Field(ge=0, description="How many detected video events were removed.")


class DeleteContentResult(BaseModel):
    """What delete_content removed. Repeating the same deletion finds nothing left and returns zero
    counts, so a retry after an uncertain outcome is safe."""

    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(description="The audit record of this deletion.")
    content_id: str = Field(description="The asset the deletion applied to, echoed back.")
    tenant: str = Field(description="The tenant the deletion applied to, after the default applied.")
    source_type: Literal["video_frame", "video_event", "transcript_segment"] | None = Field(
        default=None,
        description="The one kind of moment deleted; null when the whole asset was deleted.",
    )
    job_id: str | None = Field(
        default=None, description="The job identifier recorded with the deletion; null when none."
    )
    deleted: DeletedCounts = Field(
        description=(
            "What was removed, by kind. All zeros means this tenant held nothing matching: the "
            "content was already deleted, never indexed here, or the identifier is wrong."
        )
    )


class TextEmbedding(BaseModel):
    """One text's embedding vector. Wrapped in an object rather than returned as a bare list so the
    model that produced it travels with it: vectors from different embedding models are not
    comparable, and a vector alone gives a caller no way to tell which one it is holding."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(
        description=(
            "The embedding model that produced this vector - the tenant's, the same one that embeds "
            "its indexed moments and search queries. Only compare this vector against others from "
            "the same model."
        )
    )
    dim: int = Field(
        description=(
            "How many numbers the vector has. Reported whether or not the numbers themselves were "
            "returned, since this is what has to match to compare two vectors at all."
        )
    )
    truncated: bool = Field(
        description=(
            "Whether the embedding model's own real input limit forced this text to be shortened "
            "before embedding. True means the vector describes only the beginning of what you passed."
        )
    )
    embedding: list[float] | None = Field(
        default=None,
        description=(
            "The vector's numbers, returned only when include_vector was true; null otherwise. There "
            "is nothing to read in them directly - they are input to a similarity computation, not a "
            "description of the text."
        ),
    )


ReindexStatus = Literal["running", "completed", "completed_with_errors", "superseded"]


class ReindexScopeReport(BaseModel):
    """What this call did for the tenant's re-embedding run."""

    model_config = ConfigDict(extra="forbid")

    run_id: int | None = Field(
        default=None,
        description="The re-embedding run this call advanced, shared by every call that continues it.",
    )
    job_id: str | None = Field(
        default=None,
        description=("The job of the call that opened the run, as that caller gave it; null when it gave none."),
    )
    status: ReindexStatus | None = Field(
        default=None,
        description=(
            'The run\'s status after this call. "running" means rows remain: call again to continue. '
            '"completed" means every row is on the current vector namespace. '
            '"completed_with_errors" means the run finished with rows it could not re-embed; they '
            "stay invisible to search, and calling again starts a new run that retries them. "
            '"superseded" means the deployment\'s namespace changed while this call ran; call again.'
        ),
    )
    total: int = Field(description="How many rows this call claimed from the run, capped by `limit`.")
    processed: int = Field(description="How many were re-embedded and are searchable again.")
    skipped: int = Field(
        description=(
            "How many were replaced by index_chunk or deleted while being re-embedded. Nothing is lost: "
            "a replaced moment already carries a current vector and a deleted one is gone."
        )
    )
    failed: int = Field(
        description=(
            "How many errored while the rest continued. Those rows keep their old vector and stay "
            "invisible to search until a later run re-embeds them."
        )
    )


class ReindexResult(BaseModel):
    """What reindex did."""

    model_config = ConfigDict(extra="forbid")

    chunks: ReindexScopeReport = Field(
        description="The moment-level re-embedding pass, the one that restores searchability."
    )


class EmbeddingModelSelection(BaseModel):
    """What select_embedding_model did to the tenant's embedding model."""

    model_config = ConfigDict(extra="forbid")

    tenant: str = Field(description="The tenant the selection applies to, after the default applied.")
    model_id: str = Field(description="The tenant's embedding model now, which embeds every moment and query here.")
    previous_model_id: str = Field(
        description="The embedding model in effect before this call, the deployment default if none was selected."
    )
    changed: bool = Field(
        description=(
            "True when this call changed the model. False when model_id was already in effect, in "
            "which case nothing was written."
        )
    )
    vector_namespace: str = Field(
        description=("The embedding configuration the tenant's vectors will be built in, as model@revision@dimension.")
    )
    record_id: str | None = Field(
        default=None,
        description="The audit record of the change; null when nothing changed.",
    )
    job_id: str | None = Field(
        default=None,
        description="The job identifier recorded with the change; null when none was given or nothing changed.",
    )


class ClearedCounts(DeletedCounts):
    """How many index entries of each kind one clear_index call removed."""

    assets: int = Field(ge=0, description="How many assets were removed.")


class ClearIndexResult(BaseModel):
    """What clear_index removed. Repeating it finds nothing left and returns zero counts."""

    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(description="The audit record of this clear.")
    tenant: str = Field(description="The tenant whose index was cleared, echoed back.")
    job_id: str | None = Field(default=None, description="The job identifier recorded with the clear; null when none.")
    deleted: ClearedCounts = Field(
        description="What was removed, by kind. All zeros means the tenant's index was already empty."
    )
    reindex_superseded: bool = Field(
        description=("True when a reindex run was open for the tenant and this clear ended it as superseded.")
    )
    embedding_model: str = Field(
        description=(
            "The tenant's embedding model, which a clear does not change. Use "
            "select_embedding_model now, before indexing anything, to change it."
        )
    )
