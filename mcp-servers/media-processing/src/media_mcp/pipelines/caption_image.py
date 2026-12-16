# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The `caption_image` service: one description per published frame, and the only `partial` here.

**Everything that can refuse an image runs before any of it leaves the process**, in this order: the
workspace, the prompt profile, the artifacts' bytes and recorded provenance, whether they all came from
one video, and whether they are the kind of image this route was measured against. Refusing after a
reply arrives does not undo having uploaded somebody's media to another team's service.

**A per-image endpoint failure does not lose the batch.** Sixty-four generative calls are expensive
enough that discarding thirty-nine successes to report one clean failure would be the wrong trade, so
each image's failure becomes that image's own entry and the envelope reports `partial`. **A deadline
keeps what was described too**: the model calls stop a moment before the batch's deadline, no image is
sent after time runs out, and each image not reached carries a retryable `DEADLINE_EXCEEDED` entry, so a
caller resends only those. The deadline itself is computed from the chosen model's measured speed on this
machine (`media_mcp.inference.speed`), and a batch predicted not to fit what the caller allowed is refused
before anything is sent. **A cancellation still loses everything**, because it forbids `data` in this
repository's truth table.

**The prompt is never a caller's text.** A caller names an approved alias, `inference/prompts.py`
resolves it before a client is constructed, and the alias, its version, and the checksum of the exact
text reach the result's lineage — so a stored description says which words produced it.

No GStreamer graph is built anywhere here, which is why the result carries no pipeline block and no bus
outcome, and why this tool holds a bound of its own rather than the shared media capacity gate. It also
publishes nothing: `artifacts` is always empty.
"""

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from hashlib import sha256
from secrets import token_urlsafe
from time import monotonic_ns
from typing import cast

from anyio import CancelScope, create_task_group, current_time, fail_after, move_on_after, to_thread

from media_mcp.artifacts.read import ResolvedArtifact, WorkspaceArtifactReader
from media_mcp.contracts.caption import (
    CaptionImageData,
    CaptionImageRef,
    CaptionImageRequest,
    CaptionImageResult,
    FrameObservation,
    VisualExecutionLineage,
    require_within_caption_text_budget,
    validate_caption_text,
)
from media_mcp.contracts.common import ExecutionMetrics, SourceIdentity, StructuredError
from media_mcp.contracts.detections import NormalizedBox
from media_mcp.contracts.frames import FrameEvidence
from media_mcp.execution import LocalExecutionContext
from media_mcp.idempotency.memory import IdempotencyRepository, IdempotencyScope
from media_mcp.inference.client import (
    EXTERNAL_CONTRACT_INVALID,
    VISION_CONTRACT_VERSION,
    HttpInferenceClient,
    InferenceFailure,
    VisionRequest,
    VisionResult,
)
from media_mcp.inference.endpoint import (
    DEFAULT_VISION_PROFILE,
    HostedModel,
    InferenceEndpoint,
    ModelProfileUnsupported,
)
from media_mcp.inference.prompts import (
    PromptProfile,
    PromptProfileUnsupported,
    caption_prompt_profile,
    vision_family,
)
from media_mcp.inference.speed import DeadlinePolicy, Observation, SpeedBook, admit, speed_key
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.operation import (
    DEADLINE_EXCEEDED,
    MediaOperationCancelled,
    MediaOperationError,
    OperationFailure,
    run_idempotent_operation,
)
from media_mcp.sources.workspace import SourcePolicyError

TOOL_CONTRACT = "caption_image@0.1.0"

#: The images this tool accepts, which is exactly what `sample_frames` and `detect_objects` publish.
#: Anything else is refused rather than sent and hoped for: the read path admits only artifacts this
#: server produced, and a JPEG is the only image any of them produces.
ACCEPTED_MEDIA_TYPE = "image/jpeg"

#: The model profile a deployment configured with one vision model reports as `execution.model_profile`.
#: **A profile name, never the raw model identifier**, which is reported separately as the model that
#: actually answered. A deployment listing several models reports the name of the one the caller chose
#: (`InferenceEndpoint.vision_profiles`).
MODEL_PROFILE = DEFAULT_VISION_PROFILE

#: How many batches one server runs at once. **Not the shared media capacity gate**: no native pipeline
#: is built here, so taking that gate would block real media work behind a network call. A bound of its
#: own is still worth having on one replica, because one batch may hold a hosted connection for minutes
#: and reads a whole image into memory per call; a second concurrent caller is refused with the
#: retryable capacity code rather than queued behind an unbounded wait.
MAX_CONCURRENT_CAPTION_BATCHES = 1


@dataclass(frozen=True)
class CaptionDependencies:
    """`caption_image`'s collaborators: the hosted capability, and how to read an artifact back.

    Bundled here rather than beside the server factory's other dependency values because the service
    consumes it whole — a value the service defines is one the registration cannot assemble wrongly.

    `open_client` is a factory rather than a client because the client owns an HTTP connection pool it
    must close on every terminal path, so one is opened per *batch* inside an `async with` and reused
    for every image in it. A test substitutes a factory that puts a faked **transport** behind the real
    client; substituting the client itself would remove the boundary the whole evidence for this tool
    rests on.
    """

    endpoint: InferenceEndpoint
    open_client: Callable[[InferenceEndpoint], HttpInferenceClient] = HttpInferenceClient
    artifact_reader: WorkspaceArtifactReader = field(default_factory=WorkspaceArtifactReader)
    #: Images of one batch in flight to the endpoint at once (`MEDIA_MCP_CAPTION_CONCURRENCY`).
    concurrency: int = 1
    #: The same, per model profile name, for models that cannot take the default: a large model on the same
    #: CPUs as a small one serves far fewer requests at once.
    profile_concurrency: Mapping[str, int] = field(default_factory=dict)
    #: How fast each model has been on this machine, behind every computed deadline.
    speed: SpeedBook = field(default_factory=SpeedBook)
    deadlines: DeadlinePolicy = field(default_factory=DeadlinePolicy)

    def concurrency_for(self, profile: str) -> int:
        """Images in flight at once for the model chosen by `profile`."""
        return max(1, self.profile_concurrency.get(profile, self.concurrency))


@dataclass(frozen=True)
class _Asked:
    """What a caller chose, already resolved against what this deployment approves: the prompt and the model."""

    profile: PromptProfile
    model: HostedModel
    #: How many images go in flight at once, and where their time is kept.
    concurrency: int
    speed_key: str


@dataclass(frozen=True)
class _Run:
    """Everything one batch carries once its images are verified, so stages pass a value not a list."""

    request: CaptionImageRequest
    profile: PromptProfile
    model: HostedModel
    concurrency: int
    speed_key: str
    images: tuple[ResolvedArtifact, ...]
    source: SourceIdentity
    operation_id: str
    remaining_seconds: Callable[[], float]


def require_describable_images(images: Sequence[ResolvedArtifact]) -> None:
    """Refuse an artifact this route was never measured against, before any of it is sent.

    A pure decision on records we already hold, so the unit layer proves it without a request. The
    media type comes from what publication recorded rather than from the request, so a caller cannot
    relabel a WAV as an image; sending one would spend a model call to be told what we already knew.
    """
    if any(image.reference.media_type != ACCEPTED_MEDIA_TYPE for image in images):
        raise MediaOperationError(
            "UNSUPPORTED_MEDIA",
            f"Every image must be a published {ACCEPTED_MEDIA_TYPE} artifact.",
        )


def _unusable_reply(reason: str, error: ValueError) -> InferenceFailure:
    """One code for every reply this tool will not return, and a message that says which one it was.

    `EXTERNAL_CONTRACT_INVALID` covers all of them deliberately. The endpoint answered and we will not
    use the answer, which is the same decision for a caller as a malformed reply, and a second code for
    "well-formed but unusable" would split one decision in two — `docs/using/error-codes.md` records
    the reasoning. That is exactly why `reason` is per refusal: the message is the only place a caller
    can tell a response-budget refusal from inline media a result may never carry.
    """
    return InferenceFailure(EXTERNAL_CONTRACT_INVALID, f"{reason} ({error})", retryable=False)


def _usable_description(text: str, already_described: Sequence[str]) -> str:
    """One reply's text, or a refusal in this repository's vocabulary rather than a bare `ValueError`.

    Both rules belong to the contract that owns them — the per-description bound with its inline-media
    refusal, and the aggregate escaped-byte budget that actually delivers the response ceiling — so this
    asks them rather than restating them, and translates the answer into a registered code.

    **The budget is checked against the reply, because it cannot be checked against the request.** A
    description's length is unknowable until its call returns, so the batch is held inside the envelope
    by refusing the description that would breach it, as that image's own failure. Every description
    already paid for and inside the budget survives.

    Two `except` arms rather than one, because the per-description rules and the aggregate budget refuse
    for unrelated reasons. One message covering both reported inline media in a reply as text that would
    not fit — an inline-media refusal described as a size problem.
    """
    try:
        description = validate_caption_text(text)
    except ValueError as error:
        # Two refusals under one prefix, because each `ValueError` already names itself: text past the
        # character bound, and a data URI, which may never appear inside a result.
        raise _unusable_reply("the reply's description is not one this tool may return", error) from error
    try:
        require_within_caption_text_budget([*already_described, description])
    except ValueError as error:
        raise _unusable_reply("the description could not be carried in one response", error) from error
    return description


def _observation(
    index: int, image: ResolvedArtifact, region: NormalizedBox | None, description: str
) -> FrameObservation:
    """One described image, citing the frame and the instant publication recorded for it.

    The identifier follows the image's **submitted position**, so it neither moves when a neighbour
    fails nor changes on a replay.
    """
    return FrameObservation(
        status="ok",
        observation_id=f"obs_{index + 1:04d}",
        description=description,
        # No confidence: this route reports none, and a number invented here would read exactly like
        # one the model produced.
        confidence=None,
        region=region,
        frame_artifact=image.reference,
        evidence=FrameEvidence(
            source_id=image.provenance.source.source_id,
            artifact_id=image.reference.artifact_id,
            source_pts_ns=image.reference.source_range.start_ns,
        ),
    )


def _failed_observation(
    image: ResolvedArtifact, region: NormalizedBox | None, failure: InferenceFailure
) -> FrameObservation:
    """One image the endpoint would not describe, kept **in place** at its own index.

    It carries its frame artifact and nothing else: there is no observation, so an observation
    identifier or an evidence block here would be a citation for a description that does not exist.
    The region is echoed because it is what was asked for, which a caller resubmitting needs.
    """
    return FrameObservation(
        status="error",
        error=OperationFailure.external_stage(failure).structured_error,
        region=region,
        frame_artifact=image.reference,
    )


def _batch_failure(failures: Sequence[StructuredError], image_count: int, *, any_described: bool) -> OperationFailure:
    """The envelope's error for a batch some or none of whose images were described.

    **The code and category are the first failed image's, verbatim.** Three rules were available and
    only this one is both honest and stable: an aggregate code would have to be invented, and no such
    row exists in the registry; a "worst" failure needs a severity ranking nobody has agreed; and a
    most-common one changes which code a caller sees when two counts tie. The first failure in
    submitted order is a failure that really happened, and it is the same one on every replay. The
    per-entry errors stay authoritative for *which* images to retry, which is why the message points at
    them — but only when they are actually there to be read.

    **Retryability is not the first failure's**, because it has a non-arbitrary answer that needs no
    ranking: one idempotency key covers the whole batch, so a retry repeats every image, and repeating
    the identical call can only succeed if *every* failure could. Copied from the first failure it
    reported a rate limit as retryable while a permanently failing image sat in the batch — sending a
    caller back to a call that cannot succeed — and it changed answer when the same two failures arrived
    in the other order.
    """
    first = failures[0]
    if any_described:
        message = (
            f"{len(failures)} of {image_count} images could not be described. "
            "See data.observations for which images failed and why."
        )
    else:
        message = f"None of the {image_count} images could be described: {first.message}"
    return OperationFailure(
        code=first.code,
        category=first.category,
        message=message,
        retryable=all(failure.retryable for failure in failures),
    )


def plain_caption(text: str) -> str:
    """A reply as one plain paragraph: list markers, headings and emphasis removed, whitespace collapsed.

    Only the shape changes, never a word, so each model's own description survives while every model's
    captions read alike to whatever searches them later.
    """
    lines = (_MARKUP_LINE_START.sub("", line).strip() for line in text.splitlines())
    joined = " ".join(line for line in lines if line)
    return " ".join(_MARKUP_EMPHASIS.sub("", joined).split())


_MARKUP_LINE_START = re.compile(r"^\s*(?:#{1,6}\s+|[-*\u2022]\s+|\d+[.)]\s+)")
_MARKUP_EMPHASIS = re.compile(r"\*\*|__|`")


def cropped_jpeg(image_bytes: bytes, region: NormalizedBox) -> bytes:
    """The part of a JPEG inside `region`, as a JPEG, at least one pixel each way and within the image."""
    # Imported here: media-curation's contract tests import this module for its limits, in an environment
    # without OpenCV or numpy, and only a region crop needs them.
    # pylint: disable=import-outside-toplevel
    import cv2
    import numpy as np

    from media_mcp.pipelines.jpeg import encode_jpeg

    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise MediaOperationError("MEDIA_CORRUPT", "A frame could not be decoded to cut out its region.")
    height, width = image.shape[:2]
    left = min(int(region.x_min * width), width - 1)
    top = min(int(region.y_min * height), height - 1)
    right = max(left + 1, min(width, math.ceil(region.x_max * width)))
    bottom = max(top + 1, min(height, math.ceil(region.y_max * height)))
    try:
        return encode_jpeg(image[top:bottom, left:right], quality=90)
    except ValueError as error:
        raise MediaOperationError("MEDIA_CORRUPT", "A frame's region could not be encoded.") from error


def _fails_the_call(reply: VisionResult | BaseException | None) -> bool:
    """An error that is not the endpoint's answer for this one image, which fails the whole batch."""
    return isinstance(reply, BaseException) and not isinstance(reply, InferenceFailure)


def _out_of_time(reply: VisionResult | BaseException | None) -> bool:
    """The batch's own deadline, reached while this image was asked or before it could be."""
    return isinstance(reply, InferenceFailure) and reply.code == DEADLINE_EXCEEDED


def _not_reached() -> InferenceFailure:
    return InferenceFailure(
        DEADLINE_EXCEEDED, "the batch's deadline expired before this image was described", retryable=True
    )


#: How long before a batch's deadline its model calls stop, so what was described can still be returned.
CLOSE_OUT_SECONDS = 1.0

#: A request that timed out with less than this left of the batch ran into the batch's deadline. With more
#: left, it ran into the operator's per-request cap: that image's own failure, and the batch goes on.
_OUT_OF_TIME = 0.5


class CaptionImageService:
    def __init__(
        self,
        *,
        execution_context: LocalExecutionContext,
        caption: CaptionDependencies,
        idempotency_repository: IdempotencyRepository,
    ) -> None:
        self._execution_context = execution_context
        self._caption = caption
        self._idempotency_repository = idempotency_repository
        self._capacity = MediaOperationCapacity(MAX_CONCURRENT_CAPTION_BATCHES)

    async def caption(self, request: CaptionImageRequest) -> CaptionImageResult:
        started_ns = monotonic_ns()
        if request.workspace_id != self._execution_context.workspace_handle.workspace_id:
            return self._error_result(token_urlsafe(18), None, started_ns, OperationFailure.source_unavailable())
        try:
            model = self._caption.endpoint.vision_for(request.options.model_profile)
        except ModelProfileUnsupported as error:
            # Refused before any reservation and with no lineage, as a prompt profile is: a name this
            # deployment does not offer resolves to no model a lineage could truthfully name.
            return self._error_result(token_urlsafe(18), None, started_ns, OperationFailure.inference_stage(error))
        try:
            # Written for the chosen model's family: the same caption style, as that model reads it.
            profile = caption_prompt_profile(request.options.prompt_profile, vision_family(model.model))
        except PromptProfileUnsupported as error:
            # Refused with no client constructed and no lineage: a prompt profile that is not installed
            # has no version and no checksum, and lineage naming an alias it could not resolve would be
            # a reproduction story for a call that never happened.
            return self._error_result(
                token_urlsafe(18),
                None,
                started_ns,
                OperationFailure.inference_stage(error),
            )
        lineage = self._lineage(profile, model)
        concurrency = self._caption.concurrency_for(model.name)
        key = speed_key("caption_image", model.model, concurrency=concurrency)

        def error_result(operation_id: str, failure: OperationFailure) -> CaptionImageResult:
            return self._error_result(operation_id, lineage, started_ns, failure)

        return await run_idempotent_operation(
            repository=self._idempotency_repository,
            scope=IdempotencyScope(
                principal_id=self._execution_context.identity.principal_id,
                tenant_id=self._execution_context.identity.tenant_id,
                workspace_id=request.workspace_id,
                tool_contract=TOOL_CONTRACT,
                key=request.idempotency_key,
            ),
            request_hash=self._request_hash(request, model.name),
            capacity=self._capacity,
            execute=lambda operation_id: self._execute(
                request,
                _Asked(profile, model, concurrency, key),
                operation_id,
                lineage,
                started_ns,
            ),
            error_result=error_result,
            # This operation owns no pipeline, so it has no cancellation of its own to name. The base is
            # passed because the protocol requires a type; a caller's cancel is handled by the helper's
            # own arm, which records the cancelled outcome and re-raises the original.
            cancelled_error_type=MediaOperationCancelled,
        )

    async def _execute(
        self,
        request: CaptionImageRequest,
        asked: _Asked,
        operation_id: str,
        lineage: VisualExecutionLineage,
        started_ns: int,
    ) -> CaptionImageResult:
        # Held across the except arms so a failure raised past the reads still names the video those
        # frames came from. `None` means nothing was verified.
        verified: SourceIdentity | None = None

        def failed(failure: OperationFailure) -> CaptionImageResult:
            return self._error_result(operation_id, lineage, started_ns, failure, source=verified)

        # Decided after the reservation, so a retry under the same key replays what the first call returned
        # rather than being judged again against measurements that have moved since.
        admission = admit(
            self._caption.deadlines,
            self._caption.speed.estimate(asked.speed_key),
            len(request.images),
            request.execution.timeout_seconds,
            unit_name="images",
        )
        if admission.refusal is not None:
            return failed(OperationFailure.deadline_too_short(admission.refusal))
        try:
            # The model phase ends a moment before the call does, so the images already described can still
            # be returned when time runs out rather than lost with the rest.
            close_out = min(CLOSE_OUT_SECONDS, admission.deadline_seconds / 20)
            with fail_after(admission.deadline_seconds) as deadline:
                async with AsyncExitStack() as stack:
                    images = tuple(
                        [
                            await stack.enter_async_context(
                                self._caption.artifact_reader.lease(
                                    self._execution_context,
                                    artifact_uri=image.artifact_uri,
                                    expected_sha256=image.expected_sha256,
                                )
                            )
                            for image in request.images
                        ]
                    )
                    verified = _one_source(images)
                    require_describable_images(images)
                    return await self._described(
                        _Run(
                            request=request,
                            profile=asked.profile,
                            model=asked.model,
                            concurrency=asked.concurrency,
                            speed_key=asked.speed_key,
                            images=images,
                            source=verified,
                            operation_id=operation_id,
                            remaining_seconds=lambda: deadline.deadline - close_out - current_time(),
                        ),
                        lineage,
                        started_ns,
                    )
        except SourcePolicyError as error:
            failure = OperationFailure.source_policy(error.code, str(error))
        except MediaOperationError as error:
            failure = OperationFailure.media_stage(error)
        except InferenceFailure as error:
            # Only a whole-batch failure reaches here: a per-image one became that image's own entry.
            failure = OperationFailure.external_stage(error)
        # `TimeoutError` is a subclass of `OSError`, so it is caught first or not at all — ordered the
        # other way round an expired deadline is reported as an unreadable image.
        except TimeoutError:
            failure = OperationFailure.deadline_exceeded()
        except OSError:
            # A verified artifact whose bytes then could not be read is the same answer the reader
            # gives for one that was never published: this workspace cannot serve it.
            failure = OperationFailure.source_unavailable()
        # Every except arm above assigns it, and the try returns.
        # pylint: disable-next=used-before-assignment
        return failed(failure)

    async def _described(self, run: _Run, lineage: VisualExecutionLineage, started_ns: int) -> CaptionImageResult:
        observations, answers = await self._observations(run)
        # Counted from what the caller **submitted**, never from the list just built. Read off the
        # observations it is the same number by construction, which turns the contract's
        # "one observation per submitted image" guard into a tautology that cannot fire — and that guard
        # is the only thing standing behind the full-length invariant apart from a strict `zip` and an
        # unconditional append. Taken from the request it is a real cross-check: a skipped entry is
        # refused here rather than returned as a short list a caller would index into.
        image_count = len(run.request.images)
        described = [entry for entry in observations if entry.status == "ok"]
        # The errors rather than the entries, because that is all the envelope's own error needs and
        # the contract already guarantees a failed entry carries one.
        failures = [entry.error for entry in observations if entry.error is not None]
        if not described:
            # Nothing to carry, so this is an `error` envelope rather than a `partial` one: the truth
            # table forbids data on `error`, and a `partial` claiming zero successes would be a
            # contradiction a caller would have to unpick.
            return self._error_result(
                run.operation_id,
                lineage,
                started_ns,
                _batch_failure(failures, image_count, any_described=False),
                source=run.source,
            )
        attributed, warnings = _attributed(lineage, answers)
        return CaptionImageResult(
            status="partial" if failures else "ok",
            operation_id=run.operation_id,
            source=run.source,
            data=CaptionImageData(
                image_count=image_count,
                succeeded_count=len(described),
                failed_count=len(failures),
                observations=observations,
            ),
            artifacts=[],
            warnings=warnings,
            execution=attributed,
            metrics=ExecutionMetrics(elapsed_ns=monotonic_ns() - started_ns),
            error=(
                None if not failures else _batch_failure(failures, image_count, any_described=True).structured_error
            ),
        )

    async def _observations(self, run: _Run) -> tuple[list[FrameObservation], list[VisionResult]]:
        """One call per image under one client and one shared budget, results judged in submitted order.

        Up to `concurrency` calls are in flight at once; with the default of 1 they go one after another
        as before. Every reply is then validated in submitted order, so the budget rule sees the same
        sequence whatever order the replies arrived in.

        The list returned is always the full submitted length: a failed image is appended in place
        rather than skipped, because omitting it would shift every later index and a caller indexing
        into its own list would read one image's description as another's.
        """
        observations: list[FrameObservation] = []
        answers: list[VisionResult] = []
        described: list[str] = []
        pairs = list(zip(run.images, run.request.images, strict=True))
        started = current_time()
        async with self._caption.open_client(self._caption.endpoint) as client:
            replies, out_of_time = await self._replies(client, run, pairs)
        self._measured(run, replies, current_time() - started, out_of_time=out_of_time)
        for index, ((image, submitted), reply) in enumerate(zip(pairs, replies, strict=True)):
            try:
                if isinstance(reply, BaseException):
                    raise reply
                answer = reply
                description = _usable_description(plain_caption(answer.text), described)
            except InferenceFailure as failure:
                # A deadline included: the images already described are kept, and this one says it was not
                # reached in time, retryable, so a caller resends only what is missing.
                observations.append(_failed_observation(image, submitted.region, failure))
                continue
            described.append(description)
            answers.append(answer)
            observations.append(_observation(index, image, submitted.region, description))
        return observations, answers

    async def _replies(
        self,
        client: HttpInferenceClient,
        run: _Run,
        pairs: list[tuple[ResolvedArtifact, CaptionImageRef]],
    ) -> tuple[list[VisionResult | BaseException], bool]:
        """Each image's reply or its `InferenceFailure`, in submitted order, and whether time ran out.

        Images are sent in submitted order, at most `concurrency` at once; at the default of 1 that is
        one after another. Two events stop the batch: an error that is not an `InferenceFailure`, which
        fails the whole call, and the deadline, which keeps what was described. On either, no later image
        is sent and calls still open for later images are cancelled; calls for earlier images finish,
        because one of them may stop the batch first. The first event **in submitted order** decides, so
        the outcome does not depend on which reply arrived first: a failure there is raised, a deadline
        returns every reply with the images it reached first marked as not reached in time.
        """
        replies: list[VisionResult | BaseException | None] = [None] * len(pairs)
        open_calls: dict[int, CancelScope] = {}
        # The first image, in submitted order, whose failure fails the whole call, and the first whose
        # time ran out. Whichever comes first decides: a failure after the deadline is one that would
        # never have been reached in time.
        decided = len(pairs)
        timed_out = len(pairs)
        pending = iter(enumerate(pairs))

        def abandon_after(index: int) -> None:
            for later, call in open_calls.items():
                if later > index:
                    call.cancel()

        async def worker() -> None:
            nonlocal decided, timed_out
            for index, (image, submitted) in pending:
                if index > min(decided, timed_out):
                    return
                scope = open_calls[index] = CancelScope()
                with scope:
                    replies[index] = await self._reply(client, run, image, submitted)
                del open_calls[index]
                if index < timed_out and _out_of_time(replies[index]) and run.remaining_seconds() <= _OUT_OF_TIME:
                    # No later image can be answered in time either: none is sent, open ones are let go.
                    timed_out = index
                    abandon_after(index)
                elif index < decided and _fails_the_call(replies[index]):
                    decided = index
                    abandon_after(index)

        with move_on_after(max(run.remaining_seconds(), 0)) as phase:
            async with create_task_group() as group:
                for _ in range(min(run.concurrency, len(pairs))):
                    group.start_soon(worker)
        # An image still unanswered when the phase ended is the first time ran out for, even when a later
        # image had already failed the call: in submitted order, the deadline came first.
        if phase.cancelled_caught:
            timed_out = min(timed_out, next((i for i, reply in enumerate(replies) if reply is None), len(pairs)))
        if decided < timed_out:
            raise cast(BaseException, replies[decided])
        # What was described is kept. An image with no reply, or one past the deadline whose reply would
        # fail the call, is one time ran out for: kept in place, retryable.
        kept = [
            _not_reached() if reply is None or (index > timed_out and _fails_the_call(reply)) else reply
            for index, reply in enumerate(replies)
        ]
        return kept, timed_out < len(pairs)

    def _measured(
        self, run: _Run, replies: Sequence[VisionResult | BaseException], seconds: float, *, out_of_time: bool
    ) -> None:
        """Keep how long this batch took, so the next deadline for this model on this machine follows it.

        A batch that ran out of time is kept as "at least this long" for all its images. A finished one counts
        only the images described: an image the endpoint refused at once measured the refusal, not the model,
        and counting it would make the next batch look far faster than it is.
        """
        if out_of_time:
            self._caption.speed.record(run.speed_key, Observation(len(replies), seconds, finished=False))
            return
        described = sum(isinstance(reply, VisionResult) for reply in replies)
        if described:
            self._caption.speed.record(run.speed_key, Observation(described, seconds))

    async def _reply(
        self,
        client: HttpInferenceClient,
        run: _Run,
        image: ResolvedArtifact,
        submitted: CaptionImageRef,
    ) -> VisionResult | BaseException:
        try:
            return await self._describe(client, run, image, submitted)
        except Exception as error:  # pylint: disable=broad-exception-caught  # raised in submitted order by `_replies`
            return error

    async def _describe(
        self,
        client: HttpInferenceClient,
        run: _Run,
        image: ResolvedArtifact,
        submitted: CaptionImageRef,
    ) -> VisionResult:
        """Send one image with the approved instruction, bounded by what is left of the batch's budget.

        The bytes are read in a worker thread because an image is up to megabytes and this coroutine
        holds the event loop for every other request while it runs. The media type comes from the
        record beside those bytes, so what we tell the endpoint the payload is cannot disagree with
        what this server measured it to be.
        """
        # Abandoned on cancel: both are pure, and a deadline must not wait for a read whose result is discarded.
        image_bytes = await to_thread.run_sync(image.path.read_bytes, abandon_on_cancel=True)
        if run.profile.crops_regions and submitted.region is not None:
            # The region's own pixels, so every model describes the same thing, whether or not it reads
            # an instruction about where to look.
            image_bytes = await to_thread.run_sync(cropped_jpeg, image_bytes, submitted.region, abandon_on_cancel=True)
        return await client.describe_image(
            VisionRequest(
                prompt=run.profile.instruction(submitted.region),
                image_bytes=image_bytes,
                media_type=image.reference.media_type,
                model=run.model.model,
                max_tokens=run.profile.max_tokens,
                temperature=run.profile.temperature,
            ),
            # Recomputed per image rather than once per batch, so one slow image cannot silently
            # consume the whole operation's budget and leave the rest unreported.
            timeout_seconds=run.remaining_seconds(),
        )

    @staticmethod
    def _lineage(profile: PromptProfile, model: HostedModel) -> VisualExecutionLineage:
        """Built before the first artifact is opened, so even an early error result carries it.

        The model here is the chosen one, because an error result exists for calls that never read a
        reply. `_attributed` replaces it with what actually answered.
        """
        return VisualExecutionLineage(
            contract_version=VISION_CONTRACT_VERSION,
            tool_contract=TOOL_CONTRACT,
            model=model.model,
            # The model's own identity as its own revision, which is what a reply carrying no
            # `system_fingerprint` yields too — see `VisionResult`. Never a synthesized placeholder.
            model_revision=model.model,
            model_profile=model.name,
            prompt_profile=profile.alias,
            prompt_profile_version=profile.version,
            prompt_profile_sha256=profile.sha256,
            reproducibility="model_bound",
        )

    @staticmethod
    def _request_hash(request: CaptionImageRequest, model_profile: str) -> str:
        """The hash a reused key is compared on, with the model named as resolved.

        Omitting `model_profile` and naming the default are one request, as omitting and naming the default
        prompt profile already are, so a retry that spells the name out replays rather than conflicting.
        """
        payload = request.model_dump(mode="json", exclude={"idempotency_key"})
        payload["options"]["model_profile"] = model_profile
        return sha256(_canonical(payload)).hexdigest()

    @staticmethod
    def _error_result(
        operation_id: str,
        lineage: VisualExecutionLineage | None,
        started_ns: int,
        failure: OperationFailure,
        source: SourceIdentity | None = None,
    ) -> CaptionImageResult:
        """The failure a caller sees, naming the video whenever the images were verified.

        The source is read from the records beside those bytes rather than from the request, so an
        error result cannot echo a source this workspace never confirmed.
        """
        return CaptionImageResult(
            status=failure.status,
            operation_id=operation_id,
            source=source,
            data=None,
            artifacts=[],
            execution=lineage,
            metrics=ExecutionMetrics(elapsed_ns=monotonic_ns() - started_ns),
            warnings=[],
            error=failure.structured_error,
        )


def _one_source(images: Sequence[ResolvedArtifact]) -> SourceIdentity:
    """One call answers about one video, checked against recorded provenance.

    The consuming team's specification omits this rule; it is applied anyway, for the reason
    `detect_objects` applies it: the result envelope carries exactly one verified source, so a
    description that cannot be joined to one asset is not worth returning. Read from what publication
    recorded rather than from anything the request asserts, so a caller cannot present frames from two
    videos as one asset by relabelling them.
    """
    sources = {image.provenance.source.source_id for image in images}
    if len(sources) != 1:
        raise SourcePolicyError(
            "SOURCE_SET_INCONSISTENT",
            "Every image in one call must come from the same source.",
        )
    return images[0].provenance.source


def _attributed(
    lineage: VisualExecutionLineage, answers: Sequence[VisionResult]
) -> tuple[VisualExecutionLineage, list[str]]:
    """Lineage carrying what actually answered, and a warning if the batch was not answered once.

    One lineage block can name one model, and a gateway is a proxy in front of separate model services:
    it may reroute mid-batch. The first described reply is what lineage records, and a reply naming a
    different model or build is reported as a warning rather than dropped — a stored row claiming one
    model for descriptions two models produced is exactly the kind of quiet wrongness lineage exists to
    prevent.
    """
    answered = lineage.model_copy(update={"model": answers[0].model, "model_revision": answers[0].revision})
    others = {
        (answer.model, answer.revision)
        for answer in answers[1:]
        if (answer.model, answer.revision) != (answers[0].model, answers[0].revision)
    }
    if not others:
        return answered, []
    return answered, [
        "the batch was answered by more than one model or build, and lineage names only "
        f"{answers[0].model} at {answers[0].revision}"
    ]


def _canonical(payload: object) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
