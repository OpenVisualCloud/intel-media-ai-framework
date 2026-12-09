# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`caption_image`'s service behaviour, over a faked HTTP transport and real published frames.

**The transport is faked, never the client.** Request construction, reply validation and failure
translation are exactly what this tool depends on, so a test that substituted the client would prove
that the tool talks to a stub. What these tests establish is that our request is well formed, that a
conforming reply becomes frame-grounded evidence, and that every failure arrives as its registered
code — and **not** that the real gateway accepts any of it. Those two claims never merge.

The frames here are published through the real artifact store, the way `sample_frames` publishes one,
because the instant each observation cites comes from that recorded provenance rather than from
anything a caller says.
"""

# pylint: disable=too-many-lines,duplicate-code  # one service's batch cases; the workspace/source helpers mirror the sibling protocol test's

import base64
import json
from pathlib import PurePosixPath

import anyio
import cv2
import httpx2
import numpy as np
import pytest
from tests.unit.virtual_clock import BACKEND

from media_mcp.artifacts.provenance import ArtifactOrigin
from media_mcp.artifacts.workspace import ArtifactPublication, WorkspaceArtifactStore
from media_mcp.contracts.artifact import SourceTimeRange
from media_mcp.contracts.caption import (
    FIRST_CAPTION_PROMPT_PROFILE,
    MAX_DESCRIPTION_CHARACTERS,
    CaptionImageRef,
    CaptionImageRequest,
)
from media_mcp.contracts.common import SourceIdentity
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.inference.client import VISION_CONTRACT_VERSION, HttpInferenceClient
from media_mcp.inference.endpoint import InferenceEndpoint
from media_mcp.inference.prompts import FRAME_CAPTION_TEXT
from media_mcp.pipelines.caption_image import (
    MODEL_PROFILE,
    TOOL_CONTRACT,
    CaptionDependencies,
    CaptionImageService,
)

#: Where each frame sits in the original video. Two different instants on purpose: an observation that
#: cited the first frame's timestamp for every image would still pass a test that published one.
FIRST_FRAME_NS = 42_033_333_333
SECOND_FRAME_NS = 42_533_333_333
FRAME_DURATION_NS = 33_333_333
VISION_MODEL = "a-vision-model"
#: A real, tiny JPEG, so a region can be cut out of it; a frame's name is appended after its end marker,
#: which a decoder ignores and a fake gateway reads back.
JPEG_BYTES = cv2.imencode(".jpg", np.full((36, 64, 3), 128, dtype=np.uint8))[1].tobytes()


def _context(tmp_path):
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir(parents=True, exist_ok=True)
    return LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )


def _source(source_id: str = "c2" * 32) -> SourceIdentity:
    return SourceIdentity(
        uri="workspace://inputs/basketball.mp4",
        source_id=f"sha256:{source_id}",
        sha256=source_id,
        size_bytes=48_221_904,
    )


async def _publish_frame(
    store,
    context,
    *,
    name: str = "af_frame_0001",
    start_ns: int = FIRST_FRAME_NS,
    payload: bytes | None = None,
    media_type: str = "image/jpeg",
    source: SourceIdentity | None = None,
    region: dict[str, float] | None = None,
) -> CaptionImageRef:
    """Publish one frame the way `sample_frames` does, and return the reference a caller holds."""
    async with store.stage(context) as staged:
        staged.path.write_bytes(payload if payload is not None else JPEG_BYTES + name.encode())
        (stored,) = await store.finalize_many(
            context,
            (
                ArtifactPublication(
                    staged=staged,
                    relative_path=PurePosixPath("frames", f"{name}.jpg"),
                    origin=ArtifactOrigin(
                        artifact_id=name,
                        media_type=media_type,
                        source_range=SourceTimeRange(start_ns=start_ns, end_ns=start_ns + FRAME_DURATION_NS),
                        source=source or _source(),
                        tool_contract="sample_frames@0.1.0",
                    ),
                ),
            ),
        )
    return CaptionImageRef.model_validate(
        {
            "artifact_uri": stored.uri,
            "expected_sha256": f"sha256:{stored.sha256}",
            "region": region,
        }
    )


def _reply(text: str, *, model: str | None = None, fingerprint: str | None = None) -> dict:
    """A chat-completions reply in the shape the gateway returns for one image."""
    body: dict[str, object] = {"choices": [{"message": {"role": "assistant", "content": text}}]}
    if model is not None:
        body["model"] = model
    if fingerprint is not None:
        body["system_fingerprint"] = fingerprint
    return body


def _endpoint(**overrides: object) -> InferenceEndpoint:
    values: dict[str, object] = {
        "base_url": "https://gateway.invalid/v1",
        "api_key": "secret-key",
        "vision_model": VISION_MODEL,
        "transcribe_model": None,
        "timeout_seconds": 60.0,
    }
    values.update(overrides)
    return InferenceEndpoint(**values)  # type: ignore[arg-type]


class _Gateway:
    """A faked HTTP transport plus the factory that puts a real client in front of it.

    Every request is recorded so a test can assert what was sent — and, as often, assert that nothing
    was: showing the endpoint was never reached is how a refusal proves its ordering.
    """

    def __init__(self, *responses: httpx2.Response, endpoint: InferenceEndpoint | None = None) -> None:
        self._responses = list(responses) or [httpx2.Response(200, json=_reply("A rim and a ball."))]
        self.endpoint = endpoint or _endpoint()
        self.requests: list[httpx2.Request] = []
        self.clients_opened = 0

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self._responses[min(len(self.requests) - 1, len(self._responses) - 1)]

    def open_client(self, endpoint: InferenceEndpoint) -> HttpInferenceClient:
        self.clients_opened += 1
        return HttpInferenceClient(endpoint, transport=httpx2.MockTransport(self._handle))

    def prompts(self) -> list[str]:
        """The instruction sent with each image, read back out of the recorded payloads."""
        return [json.loads(request.content)["messages"][0]["content"][0]["text"] for request in self.requests]

    def dependencies(self) -> CaptionDependencies:
        return CaptionDependencies(endpoint=self.endpoint, open_client=self.open_client)


class _StallingGateway(_Gateway):
    """Answers the images it was given replies for, then never answers again.

    The stall is what leaves the operation's own deadline as the only thing that can end the call,
    which is what makes the outcome the assertion rather than the timing.
    """

    def open_client(self, endpoint: InferenceEndpoint) -> HttpInferenceClient:
        self.clients_opened += 1

        async def answer_then_stall(request: httpx2.Request) -> httpx2.Response:
            self.requests.append(request)
            if len(self.requests) <= len(self._responses):
                return self._responses[len(self.requests) - 1]
            await anyio.sleep_forever()
            raise AssertionError("unreachable")

        return HttpInferenceClient(endpoint, transport=httpx2.MockTransport(answer_then_stall))


class _TimingOutGateway(_Gateway):
    """Answers the images it has replies for, then reports an expired read to the client.

    A different path from a stalled transport, and the one that matters: here the **client** raises
    `DEADLINE_EXCEEDED` for one image, so a service treating every client failure as that image's own
    entry would report `partial` with a deadline inside it — a caller told two images were described
    while its budget was already gone.
    """

    def open_client(self, endpoint: InferenceEndpoint) -> HttpInferenceClient:
        self.clients_opened += 1

        def answer_then_time_out(request: httpx2.Request) -> httpx2.Response:
            self.requests.append(request)
            if len(self.requests) <= len(self._responses):
                return self._responses[len(self.requests) - 1]
            raise httpx2.ReadTimeout("the read timed out", request=request)

        return HttpInferenceClient(endpoint, transport=httpx2.MockTransport(answer_then_time_out))


class _HoldingGateway(_Gateway):
    """Holds the first call open and says when it was reached, so a cancel lands inside the batch."""

    def __init__(self) -> None:
        super().__init__()
        self.reached = anyio.Event()
        self.release = anyio.Event()

    def open_client(self, endpoint: InferenceEndpoint) -> HttpInferenceClient:
        self.clients_opened += 1

        async def hold(request: httpx2.Request) -> httpx2.Response:
            self.requests.append(request)
            self.reached.set()
            await self.release.wait()
            return httpx2.Response(200, json=_reply("A rim and a ball."))

        return HttpInferenceClient(endpoint, transport=httpx2.MockTransport(hold))


def _service(context, gateway: _Gateway) -> CaptionImageService:
    return CaptionImageService(
        execution_context=context,
        caption=gateway.dependencies(),
        idempotency_repository=InMemoryIdempotencyRepository(),
    )


def _payload(*images: CaptionImageRef, key: str = "call-1", **options) -> dict[str, object]:
    payload: dict[str, object] = {
        "idempotency_key": key,
        "images": [image.model_dump() for image in images],
    }
    if options:
        payload["options"] = options
    return payload


def _request(context, *images: CaptionImageRef, key: str = "call-1", **options):
    return CaptionImageRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            **_payload(*images, key=key, **options),
        }
    )


#: The digest lineage must carry for `frame-caption-v1`, stated **literally**. This, the profile's
#: version, and `TOOL_CONTRACT` move together, and asserting all three side by side is the only thing
#: that makes them: a prompt is versioned with the tool contract, and nothing
#: enforced it.
#:
#: The recomputation this replaces hashed the same two constants production hashes, so it could not
#: notice a prompt text edit at all — measured, and the whole fast suite stayed green while every
#: caller's descriptions changed, `prompt_profile_version` stayed "1", `TOOL_CONTRACT` stayed
#: `caption_image@0.1.0`, and idempotency records written under the old prompt kept replaying.
#:
#: So when this value has to change, the version and the tool's contract version change in the same
#: edit. Recompute it with `PromptProfile.sha256`; do not relax the assertion to a pattern.
FRAME_CAPTION_V1_SHA256 = "sha256:2015b30c78771f7f13923bd1cb7f5c52730c6b243213464e3cb7f4cf7559cad2"


@pytest.fixture
def anyio_backend():
    """A virtual clock: no deadline here can be missed because the host paused the process."""
    return BACKEND


@pytest.mark.anyio
async def test_accepts_a_conforming_caption_reply(tmp_path) -> None:
    """One description per submitted image, each citing its own frame, with per-call model lineage.

    The second image carries a region, which is echoed and, under `frame-caption-v1`, reaches the model as
    a bounded instruction over the whole frame: v1 crops nothing, so the region is what the prompt says
    rather than what the bytes are. (v2, the default, cuts the region out; its own test covers that.)
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    whole_frame = await _publish_frame(store, context)
    one_object = await _publish_frame(
        store,
        context,
        name="af_frame_0002",
        start_ns=SECOND_FRAME_NS,
        region={"x_min": 0.58, "y_min": 0.31, "x_max": 0.62, "y_max": 0.36},
    )
    gateway = _Gateway(
        httpx2.Response(
            200,
            json=_reply(
                "A player in a white jersey releases a jump shot while two defenders contest.",
                model="Florence-2-base",
                fingerprint="fp_d5f2c1",
            ),
        ),
        httpx2.Response(
            200,
            json=_reply(
                "An orange basketball passes through a white net beneath a red rim.",
                model="Florence-2-base",
                fingerprint="fp_d5f2c1",
            ),
        ),
    )

    result = await _service(context, gateway).caption(
        _request(context, whole_frame, one_object, prompt_profile=FIRST_CAPTION_PROMPT_PROFILE)
    )

    assert result.status == "ok", result.error
    assert result.error is None
    assert result.data is not None
    assert (result.data.image_count, result.data.succeeded_count, result.data.failed_count) == (
        2,
        2,
        0,
    )
    first, second = result.data.observations
    assert first.description is not None
    assert second.description is not None
    assert [entry.status for entry in (first, second)] == ["ok", "ok"]
    assert [entry.observation_id for entry in (first, second)] == ["obs_0001", "obs_0002"]
    assert first.description.startswith("A player in a white jersey")
    assert second.description.startswith("An orange basketball")
    # Never synthesized: this route reports no confidence at all.
    assert (first.confidence, second.confidence) == (None, None)
    assert first.region is None
    assert second.region is not None
    assert second.region.x_max == 0.62

    # Each entry cites its own frame, at the instant recorded when that frame was published.
    assert first.frame_artifact.artifact_id == "af_frame_0001"
    assert second.frame_artifact.artifact_id == "af_frame_0002"
    assert first.evidence is not None and second.evidence is not None
    assert first.evidence.source_pts_ns == FIRST_FRAME_NS
    assert second.evidence.source_pts_ns == SECOND_FRAME_NS
    assert first.evidence.artifact_id == "af_frame_0001"
    assert first.evidence.source_id == _source().source_id
    assert first.evidence.time_domain == "source"

    assert result.source is not None
    assert result.source.source_id == _source().source_id
    # This tool publishes nothing.
    assert result.artifacts == []
    assert result.metrics.elapsed_ns >= 0

    assert result.execution is not None
    assert result.execution.contract_version == VISION_CONTRACT_VERSION
    assert result.execution.tool_contract == TOOL_CONTRACT == "caption_image@0.1.0"
    assert result.execution.model == "Florence-2-base"
    assert result.execution.model_revision == "fp_d5f2c1"
    # The capability that was asked for, not the raw model identifier, which is reported separately.
    assert result.execution.model_profile == MODEL_PROFILE == "image-captioning"
    # These three move together, which is the whole point of asserting them side by side: a prompt is
    # versioned with the tool contract, so editing a text bumps the digest, the version, and the
    # contract version above in one change.
    assert result.execution.prompt_profile == FIRST_CAPTION_PROMPT_PROFILE
    assert result.execution.prompt_profile_version == "1"
    assert result.execution.prompt_profile_sha256 == FRAME_CAPTION_V1_SHA256
    assert result.execution.reproducibility == "model_bound"

    # One client for the whole batch, one call per image, and the region reaches the model as text.
    assert gateway.clients_opened == 1
    assert len(gateway.requests) == 2
    whole_prompt, region_prompt = gateway.prompts()
    assert whole_prompt == FRAME_CAPTION_TEXT
    assert "0.58" in region_prompt and "0.36" in region_prompt
    assert str(context.workspace_root).encode() not in gateway.requests[0].content


@pytest.mark.anyio
async def test_one_rate_limited_image_still_returns_the_descriptions_that_worked(
    tmp_path,
) -> None:
    """The reason this tool returns `partial` at all, and the only tool here that does.

    Three images, the third rate-limited. Discarding two paid-for descriptions to report a clean
    failure would be the wrong trade, so the envelope says `partial` and carries **both** data and an
    error — a caller branching only on `status` still learns that something failed.

    The failed entry stays at index 2 with its own frame artifact, because omitting it would shift
    every later index and a caller indexing into its own list would read the wrong description.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    frames = [
        await _publish_frame(
            store,
            context,
            name=f"af_frame_000{index + 1}",
            start_ns=FIRST_FRAME_NS + index * FRAME_DURATION_NS,
        )
        for index in range(3)
    ]
    gateway = _Gateway(
        httpx2.Response(200, json=_reply("A jump shot from the right side of the key.")),
        httpx2.Response(200, json=_reply("The ball in flight above the rim.")),
        httpx2.Response(
            429,
            headers={"retry-after": "30"},
            json={"error": "provider text nobody may read"},
        ),
    )

    result = await _service(context, gateway).caption(_request(context, *frames))

    assert result.status == "partial"
    assert result.data is not None, "a partial result carries the descriptions that worked"
    assert result.error is not None, "a partial result also carries an error"
    assert (result.data.image_count, result.data.succeeded_count, result.data.failed_count) == (
        3,
        2,
        1,
    )
    described, also_described, failed = result.data.observations
    assert [entry.status for entry in result.data.observations] == ["ok", "ok", "error"]
    assert described.description == "A jump shot from the right side of the key."
    assert also_described.description == "The ball in flight above the rim."

    # The failed image is present, in place, and identifiable without counting positions.
    assert failed.frame_artifact.artifact_id == "af_frame_0003"
    assert failed.observation_id is None
    assert failed.description is None
    assert failed.evidence is None
    assert failed.error is not None
    assert failed.error.code == "EXTERNAL_RATE_LIMITED"
    assert failed.error.category == "external"
    assert failed.error.retryable is True
    assert "provider text nobody may read" not in failed.error.message

    # The envelope's error is that failure verbatim, with a message pointing at the per-image ones.
    assert result.error.code == "EXTERNAL_RATE_LIMITED"
    assert result.error.category == "external"
    assert result.error.retryable is True
    assert "data.observations" in result.error.message
    assert "1 of 3" in result.error.message
    assert result.execution is not None
    assert result.artifacts == []


@pytest.mark.anyio
async def test_a_mixed_batch_is_retryable_only_when_every_failure_is(tmp_path) -> None:
    """The envelope's retryability is the conjunction of the failures', and never one of them.

    One key covers the whole batch, so a retry repeats every image. Repeating the identical call can
    therefore only succeed if **every** failure could, which is a non-arbitrary answer needing no
    severity ranking — unlike the code, which is deliberately the first failure's.

    Three images, the first rate-limited and the second answered with a description this tool may not
    return. Copying the first failure's flag reported `retryable=True` with a permanently failing image
    still in the batch, so a caller honouring the flag retried a call that cannot succeed. The mirror is
    the same defect seen from the other side, which is why this asserts the reversed order too: the code
    moves with submitted order, the flag must not.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    frames = [
        await _publish_frame(
            store,
            context,
            name=f"af_frame_000{index + 1}",
            start_ns=FIRST_FRAME_NS + index * FRAME_DURATION_NS,
        )
        for index in range(3)
    ]
    rate_limited = httpx2.Response(429, headers={"retry-after": "30"}, json={"error": "slow down"})
    unusable = httpx2.Response(200, json=_reply("x" * (MAX_DESCRIPTION_CHARACTERS + 1)))
    described = httpx2.Response(200, json=_reply("A rim and a ball."))

    result = await _service(context, _Gateway(rate_limited, unusable, described)).caption(_request(context, *frames))

    assert result.status == "partial"
    assert result.data is not None
    assert (result.data.succeeded_count, result.data.failed_count) == (1, 2)
    limited, refused, ok = result.data.observations
    assert ok.description == "A rim and a ball."
    assert limited.error is not None and refused.error is not None
    # The per-entry errors stay authoritative for which images to retry, so the retryable one keeps
    # saying so even though repeating the whole batch cannot succeed.
    assert (limited.error.code, limited.error.retryable) == ("EXTERNAL_RATE_LIMITED", True)
    assert (refused.error.code, refused.error.retryable) == ("EXTERNAL_CONTRACT_INVALID", False)

    assert result.error is not None
    assert result.error.code == "EXTERNAL_RATE_LIMITED", "the first failure's code, verbatim"
    assert result.error.category == "external"
    assert result.error.retryable is False, (
        "a batch holding a permanently failing image is not retryable, whatever failed first"
    )

    reversed_order = await _service(context, _Gateway(unusable, rate_limited, described)).caption(
        _request(context, *frames, key="call-2")
    )

    assert reversed_order.error is not None
    # Only the code follows submitted order. The flag is a property of the set.
    assert reversed_order.error.code == "EXTERNAL_CONTRACT_INVALID"
    assert reversed_order.error.retryable is False


@pytest.mark.security
@pytest.mark.anyio
async def test_rejects_malformed_or_oversized_reply(tmp_path) -> None:
    """A reply we cannot use is that image's failure, under one stable code, and the batch survives.

    Both refusals are ours rather than the endpoint's: a 200 carrying no usable content has not
    answered, and a description past the bound cannot be part of a result that fits the response
    ceiling. Neither says anything about the images beside it, which is why the third is still
    described.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    frames = [
        await _publish_frame(
            store,
            context,
            name=f"af_frame_000{index + 1}",
            start_ns=FIRST_FRAME_NS + index * FRAME_DURATION_NS,
        )
        for index in range(3)
    ]
    gateway = _Gateway(
        httpx2.Response(200, json={"model": "a-vision-model", "choices": []}),
        httpx2.Response(200, json=_reply("x" * (MAX_DESCRIPTION_CHARACTERS + 1))),
        httpx2.Response(200, json=_reply("A rim and a ball.")),
    )

    result = await _service(context, gateway).caption(_request(context, *frames))

    assert result.status == "partial"
    assert result.data is not None
    assert (result.data.succeeded_count, result.data.failed_count) == (1, 2)
    malformed, oversized, described = result.data.observations
    for entry in (malformed, oversized):
        assert entry.status == "error"
        assert entry.error is not None
        assert entry.error.code == "EXTERNAL_CONTRACT_INVALID"
        assert entry.error.category == "external"
        assert entry.error.retryable is False
    assert described.status == "ok"
    assert described.description == "A rim and a ball."
    assert result.error is not None
    assert result.error.code == "EXTERNAL_CONTRACT_INVALID"


@pytest.mark.anyio
async def test_each_unusable_reply_says_why_it_was_refused(tmp_path) -> None:
    """Three refusals share one code, and none of them may borrow another's reason.

    `EXTERNAL_CONTRACT_INVALID` is right for all three — the endpoint answered and we will not use the
    answer, which is the same decision for a caller as a malformed reply — and the message is the only
    place a caller learns *which* of them happened. One message about the response budget covered all
    three, so a reply carrying inline media was reported as a size problem: an inline-media refusal,
    which is about media never travelling inside a result, described as text that would not fit.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    frames = [
        await _publish_frame(
            store,
            context,
            name=f"af_frame_000{index + 1}",
            start_ns=FIRST_FRAME_NS + index * FRAME_DURATION_NS,
        )
        for index in range(3)
    ]
    gateway = _Gateway(
        httpx2.Response(200, json=_reply("The frame: data:image/png;base64,AAAA")),
        httpx2.Response(200, json=_reply("x" * (MAX_DESCRIPTION_CHARACTERS + 1))),
        httpx2.Response(200, json=_reply("A rim and a ball.")),
    )

    result = await _service(context, gateway).caption(_request(context, *frames))

    assert result.data is not None
    inline_media, too_long, described = result.data.observations
    assert described.status == "ok"
    assert inline_media.error is not None and too_long.error is not None
    for entry in (inline_media, too_long):
        assert entry.error is not None
        assert (entry.error.code, entry.error.retryable) == ("EXTERNAL_CONTRACT_INVALID", False)
        assert "one response" not in entry.error.message, (
            "neither of these is a response-budget refusal, and saying so hides what happened"
        )
    assert "inline data" in inline_media.error.message
    assert str(MAX_DESCRIPTION_CHARACTERS) in too_long.error.message
    # No provider text reaches a caller through any of them.
    assert "AAAA" not in inline_media.error.message


@pytest.mark.parametrize("markup", ["**", "- ", "```", "# ", "1. ", "**  **\n- "])
@pytest.mark.anyio
async def test_a_reply_of_only_formatting_fails_its_image_not_the_batch(tmp_path, markup: str) -> None:
    """Formatting is removed from every reply, and what is left of this one is nothing.

    An empty description cannot be stored (`FrameObservation.description` is at least one character), so
    it has to be refused as that image's own failure; building the observation from it raised instead and
    lost every description the batch had already paid for.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    frames = [
        await _publish_frame(
            store,
            context,
            name=f"af_frame_000{index + 1}",
            start_ns=FIRST_FRAME_NS + index * FRAME_DURATION_NS,
        )
        for index in range(2)
    ]
    gateway = _Gateway(
        httpx2.Response(200, json=_reply(markup)),
        httpx2.Response(200, json=_reply("A rim and a ball.")),
    )

    result = await _service(context, gateway).caption(_request(context, *frames))

    assert result.status == "partial" and result.data is not None
    empty, described = result.data.observations
    assert described.status == "ok" and described.description == "A rim and a ball."
    assert empty.error is not None and empty.description is None
    assert (empty.error.code, empty.error.retryable) == ("EXTERNAL_CONTRACT_INVALID", False)
    assert "empty" in empty.error.message


#: A conforming description at the character bound, made of control characters. Each of those costs
#: **six** bytes serialized, so one description spends 60,000 of the batch's 524,288-byte budget and the
#: ninth image is the one that breaches it. Two things recommend it over prose: it reaches the budget
#: with few enough images that the whole result is readable, and it is exactly the escaping a raw UTF-8
#: byte count used to miss — the same 10,000 characters are only 10,000 raw bytes, under which fifty-two
#: of them would have been admitted and the result would not have fitted one response.
_BUDGET_FILLING_DESCRIPTION = "\x01" * MAX_DESCRIPTION_CHARACTERS

#: How many of those fit: 8 x 60,000 is 480,000 and a ninth would be 540,000.
_DESCRIPTIONS_WITHIN_BUDGET = 8


@pytest.mark.security
@pytest.mark.anyio
async def test_the_budget_refuses_the_images_that_would_not_fit_one_response(tmp_path) -> None:
    """The centrepiece of this tool's design, at the layer that decides it.

    The spec asked for an over-budget batch to be refused before the calls. That is not implementable —
    a description's length is unknowable until its call returns — so the budget is checked against the
    **replies**, and the description that would breach it is refused as that image's own failure. Ten
    images, every reply conforming and every one of them large: the first eight are described and kept,
    and the two that would have pushed the result past what one response can carry are refused in place.

    Nothing about this was covered here before. The per-description character bound had a case and the
    aggregate rule had one at the contract layer, but the branch that turns a breach into one image's
    failure while keeping the paid-for descriptions beside it had none.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    frames = [
        await _publish_frame(
            store,
            context,
            name=f"af_frame_{index + 1:04d}",
            start_ns=FIRST_FRAME_NS + index * FRAME_DURATION_NS,
        )
        for index in range(10)
    ]
    # One reply, answered to every image: the gateway repeats its last response.
    gateway = _Gateway(httpx2.Response(200, json=_reply(_BUDGET_FILLING_DESCRIPTION)))

    result = await _service(context, gateway).caption(_request(context, *frames))

    assert len(gateway.requests) == len(frames), "every image was still called and paid for"
    assert result.status == "partial"
    assert result.data is not None
    assert (
        result.data.image_count,
        result.data.succeeded_count,
        result.data.failed_count,
    ) == (len(frames), _DESCRIPTIONS_WITHIN_BUDGET, len(frames) - _DESCRIPTIONS_WITHIN_BUDGET)

    described = result.data.observations[:_DESCRIPTIONS_WITHIN_BUDGET]
    refused = result.data.observations[_DESCRIPTIONS_WITHIN_BUDGET:]
    # Every description that fit survives, whole rather than shortened.
    assert [entry.status for entry in described] == ["ok"] * _DESCRIPTIONS_WITHIN_BUDGET
    assert all(entry.description == _BUDGET_FILLING_DESCRIPTION for entry in described)
    assert [entry.observation_id for entry in described][-1] == "obs_0008"

    for index, entry in enumerate(refused, start=_DESCRIPTIONS_WITHIN_BUDGET):
        assert entry.status == "error"
        assert entry.description is None and entry.evidence is None
        assert entry.frame_artifact.artifact_id == f"af_frame_{index + 1:04d}"
        assert entry.error is not None
        assert (entry.error.code, entry.error.retryable) == ("EXTERNAL_CONTRACT_INVALID", False)
        # This refusal is the response budget, and says so — unlike the two the same code covers.
        assert "one response can carry" in entry.error.message

    assert result.error is not None
    assert result.error.code == "EXTERNAL_CONTRACT_INVALID"
    assert result.error.retryable is False
    assert "2 of 10" in result.error.message

    # The point of the budget, measured rather than argued: what the caller receives fits one response.
    serialized = len(result.model_dump_json().encode("utf-8"))
    assert serialized < 1024 * 1024, f"the result serializes to {serialized} bytes"


@pytest.mark.anyio
async def test_an_expired_read_mid_batch_keeps_what_was_described(
    tmp_path,
) -> None:
    """A deadline keeps the descriptions already paid for, and says which image time ran out for.

    The batch is `partial`: the first image is described, and the second carries `DEADLINE_EXCEEDED`,
    retryable, so a caller resends only that one. The category is `execution`, because the expired bound
    is one **we** imposed rather than the endpoint failing.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    first = await _publish_frame(store, context)
    second = await _publish_frame(store, context, name="af_frame_0002", start_ns=SECOND_FRAME_NS)
    gateway = _TimingOutGateway(httpx2.Response(200, json=_reply("A rim and a ball.")))

    result = await _service(context, gateway).caption(_request(context, first, second))

    assert len(gateway.requests) == 2, "the second image was attempted and its read expired"
    assert result.status == "partial"
    assert result.data is not None
    assert [entry.status for entry in result.data.observations] == ["ok", "error"]
    late = result.data.observations[1].error
    assert late is not None
    assert (late.code, late.category, late.retryable) == ("DEADLINE_EXCEEDED", "execution", True)
    assert result.error is not None
    assert result.error.code == "DEADLINE_EXCEEDED"
    assert result.error.category == "execution"
    assert result.error.retryable is True


@pytest.mark.anyio
async def test_maps_endpoint_timeout_cancellation_and_errors(tmp_path) -> None:
    """Every abnormal ending, each in its own registered vocabulary, in one process.

    Three phases. An endpoint refusing every image is an error with nothing to carry. Our own deadline
    keeps the description already paid for and marks the image it stopped, as `partial`. **A cancellation
    loses every description the batch had**, because it forbids `data`.
    """
    context = _context(tmp_path)
    store = WorkspaceArtifactStore()
    first = await _publish_frame(store, context)
    second = await _publish_frame(store, context, name="af_frame_0002", start_ns=SECOND_FRAME_NS)

    # An endpoint that refuses every image: nothing was described, so there is no usable subset and
    # `partial` would be a contradiction.
    refused = await _service(context, _Gateway(httpx2.Response(503, json={"error": "down"}))).caption(
        _request(context, first, second, key="refused")
    )
    assert refused.status == "error"
    assert refused.data is None
    assert refused.error is not None
    assert refused.error.code == "EXTERNAL_UNAVAILABLE"
    assert refused.error.category == "external"
    assert refused.error.retryable is True
    assert "down" not in refused.error.message
    assert "data.observations" not in refused.error.message, "there are no observations to read on an error envelope"

    # Our own deadline, expiring after the first image was described and paid for.
    stalled = _StallingGateway(httpx2.Response(200, json=_reply("A rim and a ball.")))
    timed_out = await _service(context, stalled).caption(
        CaptionImageRequest.model_validate(
            {
                "workspace_id": context.workspace_handle.workspace_id,
                **_payload(first, second, key="stalled"),
                "execution": {"timeout_seconds": 1},
            }
        )
    )
    assert stalled.clients_opened == 1, "the deadline must cover the calls, not precede them"
    assert timed_out.status == "partial"
    assert timed_out.error is not None
    assert timed_out.error.code == "DEADLINE_EXCEEDED"
    # Ours, not the endpoint failing: a caller acts on the difference.
    assert timed_out.error.category == "execution"
    assert timed_out.error.retryable is True
    assert timed_out.data is not None, "a deadline keeps the description already paid for"
    assert [entry.status for entry in timed_out.data.observations] == ["ok", "error"]

    # A caller's cancellation, which is a status and carries no code at all.
    holding = _HoldingGateway()
    service = _service(context, holding)
    async with anyio.create_task_group() as task_group:
        task_group.start_soon(lambda: service.caption(_request(context, first, key="cancelled")))
        # A deadlock breaker, not a timing assertion: the call reaching the transport is what makes
        # the cancellation land inside the operation rather than before it.
        with anyio.fail_after(30):
            await holding.reached.wait()
        task_group.cancel_scope.cancel()

    replayed = await service.caption(_request(context, first, key="cancelled"))
    assert replayed.status == "cancelled"
    assert replayed.error is not None
    assert replayed.error.code is None
    assert replayed.data is None


class _ConcurrentGateway(_Gateway):
    """Answers each image with a caption naming that image, later images first, and counts how many
    calls were in flight at once — so a test can see both the bound and that order was restored."""

    def __init__(self, *, concurrency: int, failing: set[str] | None = None, description: str | None = None) -> None:
        super().__init__()
        self.concurrency = concurrency
        self.failing = failing or set()
        self.description = description
        self.in_flight = 0
        self.max_in_flight = 0

    def dependencies(self) -> CaptionDependencies:
        return CaptionDependencies(endpoint=self.endpoint, open_client=self.open_client, concurrency=self.concurrency)

    def open_client(self, endpoint: InferenceEndpoint) -> HttpInferenceClient:
        self.clients_opened += 1

        async def answer(request: httpx2.Request) -> httpx2.Response:
            self.requests.append(request)
            url = json.loads(request.content)["messages"][0]["content"][1]["image_url"]["url"]
            name = base64.b64decode(url.partition(",")[2]).removeprefix(JPEG_BYTES).decode()
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            # Later frames answer sooner, so replies arrive in the reverse of the submitted order.
            await anyio.sleep(0.01 * (10 - int(name[-2:])))
            self.in_flight -= 1
            if name in self.failing:
                return httpx2.Response(429, headers={"retry-after": "30"}, json={"error": "busy"})
            return httpx2.Response(200, json=_reply(self.description or f"The frame {name}."))

        return HttpInferenceClient(endpoint, transport=httpx2.MockTransport(answer))


def _frame_name(request: httpx2.Request) -> str:
    url = json.loads(request.content)["messages"][0]["content"][1]["image_url"]["url"]
    return base64.b64decode(url.partition(",")[2]).removeprefix(JPEG_BYTES).decode()


class _ScriptedGateway(_Gateway):
    """Answers each frame as scripted: after a delay, with a caption, an expired read, or an error
    that is not the endpoint's; a frame with no script never answers. Records which frames were sent
    and which calls were still open when the batch ended."""

    def __init__(self, *, concurrency: int, script: dict[str, tuple[float, str]]) -> None:
        super().__init__()
        self.concurrency = concurrency
        self.script = script
        self.sent: list[str] = []
        self.abandoned: list[str] = []

    def dependencies(self) -> CaptionDependencies:
        return CaptionDependencies(endpoint=self.endpoint, open_client=self.open_client, concurrency=self.concurrency)

    def open_client(self, endpoint: InferenceEndpoint) -> HttpInferenceClient:
        self.clients_opened += 1

        async def answer(request: httpx2.Request) -> httpx2.Response:
            name = _frame_name(request)
            self.sent.append(name)
            delay, outcome = self.script.get(name, (float("inf"), "never"))
            try:
                await anyio.sleep(delay)
            except anyio.get_cancelled_exc_class():
                self.abandoned.append(name)
                raise
            if outcome == "timeout":
                raise httpx2.ReadTimeout("the read timed out", request=request)
            if outcome == "broken":
                raise ConnectionResetError("the connection broke")
            return httpx2.Response(200, json=_reply(f"The frame {name}."))

        return HttpInferenceClient(endpoint, transport=httpx2.MockTransport(answer))


async def _frames(context, count: int) -> list[CaptionImageRef]:
    store = WorkspaceArtifactStore()
    return [
        await _publish_frame(
            store, context, name=f"af_frame_00{index:02d}", start_ns=FIRST_FRAME_NS + index * FRAME_DURATION_NS
        )
        for index in range(count)
    ]


@pytest.mark.anyio
async def test_the_default_sends_one_image_at_a_time(tmp_path) -> None:
    context = _context(tmp_path)
    gateway = _ConcurrentGateway(concurrency=1)

    result = await _service(context, gateway).caption(_request(context, *await _frames(context, 4)))

    assert result.status == "ok"
    assert gateway.max_in_flight == 1
    assert CaptionDependencies(endpoint=_endpoint()).concurrency == 1


@pytest.mark.anyio
async def test_concurrent_calls_stay_bounded_and_keep_the_submitted_order(tmp_path) -> None:
    """MEDIA_MCP_CAPTION_CONCURRENCY lets a batching or replicated endpoint work in parallel; the
    result must not change: every description stays with its own frame, in the order submitted."""
    context = _context(tmp_path)
    gateway = _ConcurrentGateway(concurrency=4)

    result = await _service(context, gateway).caption(_request(context, *await _frames(context, 8)))

    assert result.status == "ok"
    assert result.data is not None
    assert gateway.max_in_flight == 4
    assert gateway.clients_opened == 1, "one client per batch, shared by its concurrent calls"
    assert [o.description for o in result.data.observations] == [
        f"The frame af_frame_00{index:02d}." for index in range(8)
    ]
    assert [o.frame_artifact.artifact_id for o in result.data.observations] == [
        f"af_frame_00{index:02d}" for index in range(8)
    ]


@pytest.mark.anyio
async def test_a_failed_image_keeps_its_place_when_calls_run_concurrently(tmp_path) -> None:
    context = _context(tmp_path)
    gateway = _ConcurrentGateway(concurrency=3, failing={"af_frame_0002"})

    result = await _service(context, gateway).caption(_request(context, *await _frames(context, 5)))

    assert result.status == "partial"
    assert result.data is not None
    assert [o.status for o in result.data.observations] == ["ok", "ok", "error", "ok", "ok"]
    assert result.data.observations[2].frame_artifact.artifact_id == "af_frame_0002"
    assert result.data.observations[2].error is not None
    assert result.data.observations[2].error.code == "EXTERNAL_RATE_LIMITED"
    assert result.data.observations[3].description == "The frame af_frame_0003."


@pytest.mark.security
@pytest.mark.anyio
async def test_running_out_of_time_stops_sending_and_abandons_later_calls(tmp_path) -> None:
    """When the batch's deadline ends the model phase, nothing more is sent, calls still open are let go,
    and what was described is kept. Frame 0 answers; frames 1 and 2 never do; the budget is one second."""
    context = _context(tmp_path)
    gateway = _ScriptedGateway(concurrency=2, script={"af_frame_0000": (0.05, "ok")})

    with anyio.fail_after(10):
        result = await _service(context, gateway).caption(
            _budgeted(context, *await _frames(context, 6), timeout_seconds=1)
        )

    assert result.status == "partial"
    assert result.error is not None
    assert result.error.code == "DEADLINE_EXCEEDED"
    assert result.data is not None
    assert [entry.status for entry in result.data.observations] == ["ok"] + ["error"] * 5
    assert all(entry.error.retryable for entry in result.data.observations[1:] if entry.error is not None)
    assert sorted(gateway.sent) == ["af_frame_0000", "af_frame_0001", "af_frame_0002"], "nothing sent after it"
    assert sorted(gateway.abandoned) == ["af_frame_0001", "af_frame_0002"]


@pytest.mark.anyio
async def test_a_request_that_hits_its_own_cap_fails_only_its_image(tmp_path) -> None:
    """A read that expires with most of the batch's time left ran into the operator's per-request cap, not
    the batch's deadline: that image carries DEADLINE_EXCEEDED and every other image is still described."""
    context = _context(tmp_path)
    gateway = _ScriptedGateway(
        concurrency=1,
        script={f"af_frame_000{index}": (0.0, "timeout" if index == 1 else "ok") for index in range(4)},
    )

    result = await _service(context, gateway).caption(_request(context, *await _frames(context, 4)))

    assert result.status == "partial"
    assert result.data is not None
    assert [entry.status for entry in result.data.observations] == ["ok", "error", "ok", "ok"]
    assert len(gateway.sent) == 4


@pytest.mark.parametrize("concurrency", [1, 4])
@pytest.mark.anyio
async def test_the_failure_reported_is_the_first_in_submitted_order_not_the_first_to_arrive(
    tmp_path, concurrency: int
) -> None:
    """Frame 3's connection breaks at once; frame 1 never answers, and the one-second budget runs out on it.
    In submitted order the deadline came first, so the batch keeps frame 0 and is partial, whatever the
    concurrency and whichever event arrived first."""
    context = _context(tmp_path)
    gateway = _ScriptedGateway(
        concurrency=concurrency,
        script={
            "af_frame_0000": (0.05, "ok"),
            "af_frame_0002": (0.05, "ok"),
            "af_frame_0003": (0.0, "broken"),
            "af_frame_0004": (0.0, "ok"),
            "af_frame_0005": (0.0, "ok"),
        },
    )

    with anyio.fail_after(10):
        result = await _service(context, gateway).caption(
            _budgeted(context, *await _frames(context, 6), timeout_seconds=1)
        )

    assert result.status == "partial"
    assert result.error is not None
    assert result.error.code == "DEADLINE_EXCEEDED"
    assert result.data is not None
    statuses = [entry.status for entry in result.data.observations]
    assert statuses[:2] == ["ok", "error"] and statuses[3:] == ["error"] * 3
    assert "af_frame_0004" not in gateway.sent and "af_frame_0005" not in gateway.sent


def _budgeted(context, *images: CaptionImageRef, timeout_seconds: int) -> CaptionImageRequest:
    return CaptionImageRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            **_payload(*images),
            "execution": {"timeout_seconds": timeout_seconds},
        }
    )


@pytest.mark.anyio
async def test_the_budget_refuses_the_same_images_whatever_order_the_replies_arrive_in(tmp_path) -> None:
    """The aggregate budget is judged in submitted order. Ten budget-filling replies, all in flight
    at once and arriving last image first: the last two are refused, exactly as one at a time."""
    context = _context(tmp_path)
    statuses = {}
    for concurrency in (1, 10):
        gateway = _ConcurrentGateway(concurrency=concurrency, description=_BUDGET_FILLING_DESCRIPTION)
        result = await _service(context, gateway).caption(
            _request(context, *await _frames(context, 10), key=f"budget-{concurrency}")
        )
        assert result.data is not None
        assert gateway.max_in_flight == concurrency
        statuses[concurrency] = [entry.status for entry in result.data.observations]

    expected = ["ok"] * _DESCRIPTIONS_WITHIN_BUDGET + ["error"] * (10 - _DESCRIPTIONS_WITHIN_BUDGET)
    assert statuses == {1: expected, 10: expected}
