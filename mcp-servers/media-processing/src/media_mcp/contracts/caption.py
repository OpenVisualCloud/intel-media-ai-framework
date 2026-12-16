# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What a model said about a frame, and the batch envelope `caption_image` returns it in.

**This is the one result shape in the repository that reaches `partial`.** Every other tool is
all-or-nothing, and that is right for them: republishing a chunk set is cheap. Here it is not — a batch
of sixty-four generative calls can be rate-limited on the fortieth, and discarding thirty-nine
successful paid-for model calls to report a clean failure would be the wrong trade. So each entry
carries its own status and its own error, and the envelope reports `ok`, `partial`, or `error`.

Two consequences of that arrangement are surprising enough to be worth stating where the models live:

- **`observations` is always the full submitted length, in submitted order.** A failed entry is
  *present*, carrying its own `frame_artifact` and nulls for the observation, rather than omitted:
  dropping it would silently shift every later index and a caller indexing into its own list would
  attribute one image's description to another.
- **A batch that runs out of time keeps what it described.** Each image not reached carries a
  retryable `DEADLINE_EXCEEDED` entry and the envelope is `partial`; only when no image was described
  is it `error`, because `error` forbids `data` in this repository's truth table. The deadline follows
  the chosen model's measured speed, and a batch predicted not to fit is refused with
  `DEADLINE_TOO_SHORT` before anything is sent.
- **A cancelled batch loses every description it had already paid for**, because `cancelled` forbids
  `data`.
"""

import json
import re
from collections.abc import Iterable
from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from media_mcp.contracts.artifact import ArtifactRef
from media_mcp.contracts.common import (
    IDEMPOTENCY_KEY_DESCRIPTION,
    WORKSPACE_ID_DESCRIPTION,
    ContractModel,
    ErrorField,
    ExecutionMetrics,
    OperationIdField,
    ResultContractModel,
    ResultSourceField,
    StatusField,
    StructuredError,
    WarningsField,
    validate_result_state,
)
from media_mcp.contracts.detections import DetectionImageRef, NormalizedBox
from media_mcp.contracts.frames import FrameEvidence
from media_mcp.contracts.model_profile import model_profile_field

#: RFC 2045 (and RFC 7230) `token`: one or more of the characters a MIME type or parameter may use.
_MIME_TCHARS = r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+"
_DATA_URI_TOKEN = re.compile(
    rf"(?<![A-Za-z0-9+._-])data:(?:{_MIME_TCHARS}/{_MIME_TCHARS})?"
    rf"(?:;{_MIME_TCHARS}={_MIME_TCHARS})*(?:;base64)?,"
    r"(?:%[0-9A-Fa-f]{2}|[!$&'()*+,./:;=?@_~0-9A-Za-z-])*"
    r"(?=$|[\s<>\"\[\]{}`])",
    re.IGNORECASE,
)

#: How many images one call may describe. One hosted call per image, so the bound is about the batch's
#: cost inside one deadline rather than about decode work: at roughly 3.4 seconds a call, sixty-four
#: sequential calls are about 220 seconds, inside the 300-second cap but not by much.
#:
#: **That per-call figure is the requesting specification's estimate, not a measurement taken here.**
#: This repository has timed no call against the real endpoint — the 2026-08-25 probe recorded none —
#: so it sizes the bound and nothing more. Anything that needs a measured latency needs the measurement
#: first.
MAX_CAPTION_IMAGES_PER_REQUEST = 64

#: What one description may carry. A character bound because that is what a JSON Schema can state, and
#: what a consumer generating types from the published document should see.
MAX_DESCRIPTION_CHARACTERS = 10_000

#: What all of a batch's descriptions may carry together, in **JSON-escaped** bytes. **This is the bound
#: that delivers the 1 MiB response ceiling** (`docs/using/contract-semantics.md#media-operating-envelope`),
#: and neither of the bounds above does: sixty-four descriptions at the character bound are 640,000
#: characters, which is 2.4 MiB in a three-byte script — every entry legal and the response impossible.
#:
#: The arithmetic, pinned by the measurement in `tests/contract/test_caption_contract.py`: one entry's
#: fixed structure — its status, its echoed frame artifact, and its evidence — costs about 650 bytes
#: serialized, the envelope's other blocks about 590 between them, so at both bounds at once
#: 64 x 650 + 590 + 524,288 = 566,478 bytes, or 0.54 MiB.
#:
#: **Escaped bytes rather than raw ones, because the ceiling is on the serialized document.** A
#: character budget cannot state this arithmetic at all — it is three times looser for a CJK caption and
#: four times for one carrying emoji — but a raw byte count is only a *lower* bound on what reaches the
#: wire: `"` and `\` cost two serialized bytes each and a control character six. Sixty-four descriptions
#: of 8,192 quote characters are exactly 524,288 raw bytes, and serialized to 1,090,895 — accepted by a
#: raw budget, every entry inside the character bound, and past the ceiling. `json_escaped_text_bytes`
#: is what charges each description what it will actually cost.
#:
#: The spec asked for a batch over the bound to be refused with `SOURCE_LIMIT_EXCEEDED` before the
#: calls. That is not implementable: a description's length is unknowable until its call returns. So
#: this is checked against the **replies**, exactly as a transcript's aggregate budget is, and the
#: description that would breach it is refused as that image's own failure — which keeps every
#: paid-for description that does fit.
MAX_BATCH_DESCRIPTION_TEXT_BYTES = 512 * 1024

#: The most one batch may be given, which is also the default ceiling of a computed deadline
#: (`media_mcp.inference.speed.DeadlinePolicy`). How long a batch actually gets is computed from the chosen
#: model's measured speed on this machine, so this bound only stops a caller asking for more than an hour.
MAX_CAPTION_TIMEOUT_SECONDS = 3600

#: The prompt every call uses unless a caller names another. Declared with the request contract rather
#: than with the registry that holds the text, because the alias is caller-visible request vocabulary
#: and this is the model whose advertised schema states its default; `media_mcp.inference.prompts`
#: owns the text, the version, and the checksum that alias resolves to.
DEFAULT_CAPTION_PROMPT_PROFILE = "frame-caption-v2"

#: The first approved alias, kept so a caller that names it keeps the captions it had.
FIRST_CAPTION_PROMPT_PROFILE = "frame-caption-v1"


def validate_no_inline_media_data_uri(value: str) -> str:
    if _DATA_URI_TOKEN.search(value):
        raise ValueError("description cannot contain inline data")
    return value


def validate_caption_text(value: str) -> str:
    """One rule for a description, callable outside a validator.

    Three things are refused: empty text, which `FrameObservation.description` cannot hold and which is
    what a reply of only formatting leaves once `plain_caption` removes it; text past the character
    bound, which cannot be part of a batch that fits the response ceiling; and an inline data URI, which
    is media travelling inside a result and which a result may never carry. Model-produced free text is
    where all three arrive.

    Callable rather than only a validator so the service can translate the refusal into a registered
    failure code for that one image, instead of letting a bare `ValueError` escape a batch that has
    already paid for its other descriptions.
    """
    if not value:
        raise ValueError("description is empty")
    if len(value) > MAX_DESCRIPTION_CHARACTERS:
        raise ValueError(f"description exceeds {MAX_DESCRIPTION_CHARACTERS} characters")
    validate_no_inline_media_data_uri(value)
    return value


def json_escaped_text_bytes(text: str) -> int:
    """What `text` costs inside a serialized JSON string, which is what a response ceiling counts.

    A raw UTF-8 byte count is not that number, and the difference is not small: `"` and `\\` each cost
    two serialized bytes and a control character six, so a raw count is only a **lower bound** on what
    reaches the wire. It is also the wrong worst case — a three-byte CJK character costs three either
    way, making the heaviest raw text the *lightest* to escape, so a budget checked raw is loosest
    exactly where a provider's reply is most expensive to serialize.

    `json.dumps` rather than a table of per-character costs, so the arithmetic is the standard library's
    and cannot drift from what a serializer emits. The two quotes it adds are not part of the text.

    Shared with `media_mcp.contracts.transcript`, whose aggregate budget delivers the same ceiling and
    must count it the same way. One helper rather than two, for the reason `validate_caption_text`'s
    inline-media rule is shared: two definitions of one measurement are two chances to be wrong.
    """
    return len(json.dumps(text, ensure_ascii=False).encode("utf-8")) - 2


def require_within_caption_text_budget(texts: Iterable[str]) -> None:
    """Refuse descriptions that together outgrow one response.

    The bound the ceiling actually needs, because the ceiling constrains the total and neither the
    image count nor one description's length does. Each description is charged what it costs
    **serialized**, since a JSON document is what the ceiling bounds.
    """
    total = sum(json_escaped_text_bytes(text) for text in texts)
    if total > MAX_BATCH_DESCRIPTION_TEXT_BYTES:
        raise ValueError(
            f"descriptions total {total} JSON-escaped bytes, above the "
            f"{MAX_BATCH_DESCRIPTION_TEXT_BYTES} bytes one response can carry"
        )


class CaptionImageRef(DetectionImageRef):
    """One image to describe, optionally narrowed to one region of it.

    The artifact fields are `detect_objects`' own, inherited rather than restated so one rule governs
    an artifact input wherever it is accepted: a `workspace://inputs/...` URI is refused here too.
    """

    region: NormalizedBox | None = Field(
        default=None,
        description=(
            "Describe only this part of **this** image, normalized 0 to 1. Per-image rather than "
            "per-call, so one batch may mix whole frames and object regions: pass a detection's own "
            "box here to describe one object without publishing a crop. Omit for the whole image. "
            "Under frame-caption-v2, the default, the region is cut out of the image and only its pixels "
            "are sent, so every model describes exactly that part. Under frame-caption-v1 the image is not "
            "cropped and the region is an instruction over the whole frame, which a model may disregard."
        ),
    )


#: The handler's own annotation for the image list. The bound has to live here as well as on the
#: request model, because the SDK derives the **advertised** schema from the handler signature and that
#: schema is the only text a calling model reads: a bound only the request enforces is a refusal a
#: caller cannot see coming.
CaptionImagesArgument = Annotated[
    list[CaptionImageRef],
    Field(
        min_length=1,
        max_length=MAX_CAPTION_IMAGES_PER_REQUEST,
        description=(
            "The frame or crop artifacts to describe, 1 to 64, in your order. Every image must come "
            "from one source: one call answers about one video."
        ),
    ),
]


class CaptionImageOptions(ContractModel):
    """How to describe. One prompt for the whole batch, so lineage is per call."""

    prompt_profile: str = Field(
        default=DEFAULT_CAPTION_PROMPT_PROFILE,
        min_length=1,
        description=(
            "An installed, approved prompt alias: frame-caption-v2, the default, asks for one dense factual "
            "paragraph and cuts a region out of its image before sending it; frame-caption-v1 is the shorter "
            "original. One outside the approved "
            "set is refused with ANALYSIS_PROFILE_UNSUPPORTED before any model is called. It applies "
            "to every image in the batch: there is no per-image prompt, and **no raw prompt text is "
            "accepted** — a caller-supplied prompt would make the result unreproducible and would put "
            "prompt injection inside a governed tool. The alias, its version, and the checksum of the "
            "exact text come back in the result's lineage."
        ),
    )
    model_profile: str | None = model_profile_field("vision")


class CaptionImageExecution(ContractModel):
    """The deadline for one batch."""

    timeout_seconds: int | None = Field(
        default=None,
        ge=1,
        le=MAX_CAPTION_TIMEOUT_SECONDS,
        description=(
            "The most this batch may take, in seconds, at most 3600. **Omit it** to let the server compute "
            "the deadline from how fast the chosen model has been on this machine for this many images. A "
            "batch predicted to need longer than the value given is refused at once with DEADLINE_TOO_SHORT, "
            "saying how many images would fit, rather than run and run out of time. When a deadline does "
            "expire, the images already described are kept and the result is partial; each image not "
            "reached carries DEADLINE_EXCEEDED, retryable, so send those again."
        ),
    )


class CaptionImageRequest(ContractModel):
    workspace_id: str = Field(min_length=1, description=WORKSPACE_ID_DESCRIPTION)
    idempotency_key: str = Field(
        min_length=1,
        max_length=256,
        description=(
            f"{IDEMPOTENCY_KEY_DESCRIPTION} **One key covers the whole batch**, so a retry after a "
            "partial result repeats every image rather than only the failed ones, and resubmitting "
            "just the failed images is a different request that needs a new key. Batch in groups you "
            "are willing to repeat."
        ),
    )
    images: CaptionImagesArgument
    options: CaptionImageOptions = Field(default_factory=CaptionImageOptions)
    execution: CaptionImageExecution = Field(default_factory=CaptionImageExecution)


class FrameObservation(ContractModel):
    """One submitted image's answer: a description of the frame or of one region, or why it failed.

    **A failed entry is present rather than omitted**, so the list stays aligned with the images as
    submitted. It carries its own `frame_artifact` — so a caller can tell which image failed without
    counting positions — and nothing else about an observation, because there was none.
    """

    status: Literal["ok", "error"] = Field(
        description=(
            'Whether this image was described. "error" entries appear only in a partial result; a '
            "batch where none succeeded is an error envelope carrying no data at all."
        )
    )
    error: StructuredError | None = Field(
        default=None,
        description=(
            "Why this image failed, or null when it succeeded. The same shape as the envelope's "
            "error, so a caller can retry only the retryable ones in a later batch — under a new "
            "idempotency key, because one key covers the whole call."
        ),
    )
    observation_id: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Identifier for this observation **within this result only**, stable across a replayed "
            "call, and derived from the image's position so it does not move when another image "
            "fails. What a timeline entry or a summary claim cites. Not globally unique — obs_0001 "
            "recurs in every result, so a stored row needs the source, the tool contract, and the "
            "idempotency key alongside it. Null on a failed entry."
        ),
    )
    description: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_DESCRIPTION_CHARACTERS,
        description=(
            "The description text. Validated to carry no inline media: a data URI is refused, so a "
            "model cannot smuggle bytes into a field meant for prose. **This is the field to embed.** "
            "Null on a failed entry."
        ),
    )
    confidence: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "The model's own confidence, or null when it reports none — which is the usual case for a "
            "captioning model, and always the case over this route. **Never synthesized**: a number "
            "invented here would read exactly like one the model produced."
        ),
    )
    region: NormalizedBox | None = Field(
        default=None,
        description=(
            "The part of the image this describes, echoed back, or null for the whole image. Persist "
            "it so a stored observation records what it was about rather than leaving a reader to "
            "assume the frame."
        ),
    )
    frame_artifact: ArtifactRef = Field(
        description=(
            "The submitted artifact, echoed in full from the record this server wrote when it was "
            "published, so a stored observation is self-contained. **Present even on a failed entry.**"
        )
    )
    evidence: FrameEvidence | None = Field(
        default=None,
        description=(
            "What to cite when this observation is stored or reported, validated to cite this "
            "entry's own frame: the artifact identifier must match and the timestamp must equal that "
            "artifact's source_range.start_ns, so a description can never be attributed to a frame it "
            "did not come from. Null on a failed entry."
        ),
    )

    @field_validator("description")
    @classmethod
    def reject_inline_media(cls, value: str | None) -> str | None:
        return None if value is None else validate_no_inline_media_data_uri(value)

    @model_validator(mode="after")
    def validate_entry_state(self) -> Self:
        """An entry is a whole observation or a whole failure, and it always cites its own frame."""
        described = (self.observation_id, self.description, self.evidence)
        if self.status == "ok":
            if self.error is not None:
                raise ValueError("a described image carries no error")
            if any(part is None for part in described):
                raise ValueError("a described image requires an observation id, a description, and evidence")
        else:
            if self.error is None:
                raise ValueError("a failed image requires an error")
            if any(part is not None for part in described):
                raise ValueError("a failed image carries no observation id, description, or evidence")
        if self.evidence is not None and (
            self.evidence.artifact_id != self.frame_artifact.artifact_id
            or self.evidence.source_pts_ns != self.frame_artifact.source_range.start_ns
        ):
            raise ValueError("observation evidence must cite the submitted frame")
        return self


class VisualExecutionLineage(ContractModel):
    """How a description was produced, so a stored observation can be reproduced or invalidated.

    Model *and* prompt, because a caption is a function of both: changing either changes the text, and
    a consumer that re-embeds descriptions has to be able to see that it did. Lineage is per call —
    one model and one prompt describe every image in a batch — and never says anything about the
    frames, which is evidence's job.

    Published inside the sealed `provenance` document, so it carries no pipeline or configuration
    identity: no GStreamer graph runs for a hosted call, and naming one would be lineage describing
    nothing.
    """

    contract_version: str = Field(
        min_length=1,
        description=(
            "Which reading of the endpoint's reply produced this, as route@revision. **Not the "
            "endpoint's own version**, which it does not publish: it names the route and the reply "
            "shape this server requires, and it moves when those rules change."
        ),
    )
    tool_contract: str = Field(
        min_length=1,
        description=(
            "The tool and its contract version, as name@x.y.z. Caller-visible rather than "
            "bookkeeping: it scopes idempotency replay, and a prompt change bumps it."
        ),
    )
    model: str = Field(
        min_length=1,
        description=(
            "Which model answered, as the reply itself named it rather than the capability that was "
            "asked for — so a gateway routing to another model is visible here."
        ),
    )
    model_revision: str = Field(
        min_length=1,
        description=(
            "Which build of that model answered. **Persist this on every vector row**: a revision "
            "change invalidates an embedding. As fine as the reply allows, which on a route reporting "
            "no build identity is the model identity itself — never a synthesized placeholder."
        ),
    )
    model_profile: str = Field(
        min_length=1,
        description=(
            "The model profile that was asked for, by the name this deployment gives it, such as "
            "image-captioning. Never a URL and never a raw model identifier, which is reported above as "
            "what answered."
        ),
    )
    prompt_profile: str = Field(
        min_length=1,
        description=(
            "The approved prompt alias used, which applied to every image in the call. No raw prompt "
            "text is ever accepted, so this plus the version and checksum below is the whole record "
            "of what the model was asked."
        ),
    )
    prompt_profile_version: str = Field(
        min_length=1,
        description=(
            "The prompt's version. A prompt change changes the text, so it invalidates an embedding "
            "as surely as a model change does."
        ),
    )
    prompt_profile_sha256: str = Field(
        pattern=r"^sha256:[0-9a-f]{64}$",
        description=(
            "Checksum of the exact prompt text, as sha256: followed by 64 lowercase hexadecimal "
            "characters. It covers every text the profile can send, so it changes when the "
            "whole-image instruction or the region instruction does."
        ),
    )
    reproducibility: Literal["model_bound"] = Field(
        default="model_bound",
        description=(
            'Always "model_bound". A model produced this text, so the same call can answer '
            "differently — never cache a description as though it were a fact about the source."
        ),
    )


class CaptionImageData(ContractModel):
    """The descriptions, per image, in the order they were submitted."""

    image_count: int = Field(
        ge=1,
        le=MAX_CAPTION_IMAGES_PER_REQUEST,
        description="How many images were submitted, echoed back.",
    )
    succeeded_count: int = Field(
        ge=1,
        le=MAX_CAPTION_IMAGES_PER_REQUEST,
        description=(
            "How many produced a description. At least one whenever data is present: a batch where "
            "none succeeded is reported as an error carrying no data."
        ),
    )
    failed_count: int = Field(
        ge=0,
        le=MAX_CAPTION_IMAGES_PER_REQUEST - 1,
        description=(
            "How many did not. Zero on ok, and never equal to image_count, because that case is an "
            "error envelope rather than a partial one."
        ),
    )
    observations: list[FrameObservation] = Field(
        min_length=1,
        max_length=MAX_CAPTION_IMAGES_PER_REQUEST,
        description=(
            "One entry per submitted image, **in submitted order and always the full length**, so a "
            'caller can index into their own list. A failed entry is present with status "error" '
            "rather than omitted — omitting it would silently shift every later index."
        ),
    )

    @model_validator(mode="after")
    def validate_counts_and_budget(self) -> Self:
        """The counts are a function of the entries, and the descriptions must fit one response."""
        if len(self.observations) != self.image_count:
            raise ValueError("one observation per submitted image, in submitted order")
        described = [entry for entry in self.observations if entry.status == "ok"]
        if (self.succeeded_count, self.failed_count) != (
            len(described),
            len(self.observations) - len(described),
        ):
            raise ValueError("the counts must agree with the observations they summarize")
        require_within_caption_text_budget(entry.description for entry in described if entry.description is not None)
        return self


class CaptionImageResult(ResultContractModel):
    status: StatusField
    operation_id: OperationIdField
    source: ResultSourceField
    data: CaptionImageData | None
    artifacts: list[ArtifactRef] = Field(
        default_factory=list,
        max_length=0,
        description=(
            "Always empty. This tool publishes nothing: it describes artifacts another tool "
            "published and returns the descriptions inline."
        ),
    )
    warnings: WarningsField
    execution: VisualExecutionLineage | None = Field(
        description=(
            "Which model and which prompt produced these descriptions, and that the answer is "
            "model-bound. One model and one prompt per call, so this is per batch rather than per "
            "observation. Null only when the call failed before a prompt profile was resolved, which "
            "is the one thing lineage here cannot name without inventing a checksum."
        )
    )
    metrics: ExecutionMetrics
    error: ErrorField

    @model_validator(mode="after")
    def validate_status_state(self) -> Self:
        """The envelope rule, plus what `partial` means for this tool specifically.

        `partial` carries data **and** error, which the shared table already requires. What it adds
        here is that the two agree: an `ok` result whose entries include a failure would let a caller
        branching only on status miss it, which is the whole reason per-item failure is never reported
        under `ok`.
        """
        validate_result_state(status=self.status, data=self.data, error=self.error)
        if self.status in {"ok", "partial"} and self.execution is None:
            raise ValueError("described images require model and prompt lineage")
        if self.data is not None:
            expected = "partial" if self.data.failed_count else "ok"
            if self.status != expected:
                raise ValueError(f"{self.data.failed_count} failed images must be reported as {expected}")
        return self
