# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Mapping
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.config import JsonDict
from pydantic.types import JsonValue

#: Descriptions for the request fields every tool shares. They reach the advertised JSON Schema, which
#: is the only thing an agent calling these tools can read: a bare field name and type cannot say where
#: a value comes from or what happens when it is reused. Defined here rather than per model so the eight
#: request contracts cannot describe the same field differently, and worded to match the parameter table
#: in `docs/using/tool-api.md`.
WORKSPACE_ID_DESCRIPTION = (
    "Optional, and normally omitted: this server serves exactly one workspace and addresses that one "
    "when the field is absent. Supply it only to have the call refused if the server has since been "
    "restarted onto a different workspace — a value that does not match is reported as "
    "SOURCE_UNAVAILABLE, the same code as a source that cannot be read."
)
IDEMPOTENCY_KEY_DESCRIPTION = (
    "Your own name for one attempt, so that a retry returns the first attempt's recorded result "
    "instead of doing the work again. Reuse it with the same arguments to retry; reuse it with "
    "different arguments and the call is refused with IDEMPOTENCY_CONFLICT. Any string of 1 to 256 "
    "characters is valid, and a UUID is a reasonable choice."
)

#: The same texts as annotations for a handler parameter. **The advertised input schema is derived from
#: the handler signature, not from the request model**, so a description on the model alone never reaches
#: a caller for a scalar argument. The key's alias carries the request model's 1..256 length bound as
#: well: the model runs after the SDK has accepted the arguments, so a bound only the model knew made a
#: refused key escape the handler as a bare `Error executing tool`, with no field named, while the
#: schema promised any string. Stated here, the SDK refuses it like every other argument.
#:
#: `workspace_id` is optional **only as an argument**. The request model still requires it, because the
#: handler fills the absent one in from the workspace the server was configured with: a caller that
#: omits it and a caller that supplies the right one therefore produce the identical request, which is
#: what keeps one idempotency key from hashing two ways.
WorkspaceIdArgument = Annotated[str | None, Field(description=WORKSPACE_ID_DESCRIPTION)]
IdempotencyKeyArgument = Annotated[str, Field(min_length=1, max_length=256, description=IDEMPOTENCY_KEY_DESCRIPTION)]


ApplicationStatus = Literal["ok", "partial", "cancelled", "error"]
#: What the media tools' metrics admit as a run's bus outcome and final state. The graph runner reports
#: both as plain strings and the metrics model validates them, so a `cast` to these only tells the type
#: checker what that validation already enforces.
BusOutcome = Literal["eos", "error", "cancelled"]
PipelineFinalState = Literal["NULL"]

ErrorCategory = Literal[
    "source",
    "media",
    "execution",
    "artifact",
    "inference",
    "external",
    "curation",
]
"""The stage that failed, as a client receives it.

`docs/using/error-codes.md` owns this vocabulary and the reason it is *not* the failure-code
grouping: the category names the failing stage, so one code can arrive with different categories
from different stages. The set covers the media operations, the local inference stage, the
external capability and data-plane bindings, and this server's own curation verdicts, because all of them
emit through `StructuredError`.
"""


class SourceClassification(StrEnum):
    """The data classification of a source, which gates external model invocation.

    One vocabulary for the whole repository, so a capability that gates on classification checks the
    same set against its own model-profile policy. Not every external capability gates: the VLM and
    summarization bindings do, per `VLMMCP-003`, and the ASR binding does not — that asymmetry
    predates this vocabulary and is a gap to close deliberately, not something the enum implies.
    """

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


_RESULT_STATE_PRESENCE: dict[ApplicationStatus, tuple[bool, bool]] = {
    "ok": (True, False),
    "partial": (True, True),
    "cancelled": (False, True),
    "error": (False, True),
}


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _add_result_state_json_schema(schema: JsonDict) -> None:
    alternatives: list[JsonValue] = []
    for status, (requires_data, requires_error) in _RESULT_STATE_PRESENCE.items():
        required: list[JsonValue] = ["status", "data"]
        if requires_error:
            required.append("error")
        alternatives.append(
            {
                "properties": {
                    "status": {"const": status},
                    "data": ({"not": {"type": "null"}} if requires_data else {"type": "null"}),
                    "error": ({"not": {"type": "null"}} if requires_error else {"type": "null"}),
                },
                "required": required,
            }
        )
    schema["oneOf"] = alternatives


class ResultContractModel(ContractModel):
    model_config = ConfigDict(json_schema_extra=_add_result_state_json_schema)


def external_response_json_schema(
    *output_fields: str,
    empty_when_absent: tuple[str, ...] = (),
) -> Callable[[JsonDict], None]:
    """Emit the status-to-presence rule of an assumed external response into its schema.

    Without this the rule lives only in a `model_validator`, so a reader of the published document
    — the deliverable another workstream actually implements against — sees nothing forbidding an
    `error` response that also carries a live payload. That is the "half-visible" state these
    contracts exist to make impossible, and a rule only Python enforces does not make it so.
    """

    def add(schema: JsonDict) -> None:
        alternatives: list[JsonValue] = []
        for status, payload_present in (
            ("ok", True),
            ("cancelled", False),
            ("error", False),
        ):
            properties: JsonDict = {"status": {"const": status}}
            for field in output_fields:
                properties[field] = {"not": {"type": "null"}} if payload_present else {"type": "null"}
            for field in empty_when_absent:
                # A list-valued payload is *emptied* rather than nulled when there is no output,
                # so "no segments" needs `maxItems`, not a null check.
                properties[field] = {} if payload_present else {"maxItems": 0}
            properties["error"] = {"type": "null"} if status != "error" else {"not": {"type": "null"}}
            # `error` is *required* only on the error branch. Requiring non-null is vacuous when
            # the key is absent, which let the document accept an error carrying no error — but
            # requiring it on the cancelled branch too would demand an explicit `"error": null`,
            # which the models do not, and omitting a null-valued optional field is ordinary JSON.
            required: list[JsonValue]
            if payload_present:
                required = ["status", *output_fields]
            elif status == "error":
                required = ["status", "error"]
            else:
                required = ["status"]
            alternatives.append({"properties": properties, "required": required})
        schema["oneOf"] = alternatives

    return add


def discriminated_requirements_json_schema(
    *,
    field: str,
    requirements: Mapping[str, Mapping[str, JsonDict]],
) -> Callable[[JsonDict], None]:
    """Emit per-value list-arity rules for a discriminated model into its schema.

    Conditional requirements *are* expressible in JSON Schema, through `if`/`then`, and so are their
    inverses — "a complete run states no refusal" is as much a rule as "a failed run states one".
    Emitting only the forward direction and calling the rest inexpressible would misdescribe the
    published document to the workstream implementing from it.

    `requirements` maps each value of `field` to the list constraints that hold for it, e.g.
    `{"failed": {"refusal_reasons": {"minItems": 1}}}`.
    """

    def add(schema: JsonDict) -> None:
        schema["allOf"] = [
            {
                "if": {"properties": {field: {"const": value}}, "required": [field]},
                "then": {
                    "properties": dict(constraints),
                    "required": [name for name, rule in constraints.items() if rule.get("minItems")],
                },
            }
            for value, constraints in requirements.items()
        ]

    return add


class StructuredError(ContractModel):
    """Why a call failed, in a vocabulary a caller may branch on.

    Branch on `code`. Cancellation is not a failure and carries no code at all, which is the one
    case where this block appears with `code` null.
    """

    code: str | None = Field(
        description=(
            "The failure code to branch on, from the closed registry this server publishes. Null "
            "only when the operation was cancelled, which is an outcome rather than a failure."
        )
    )
    category: ErrorCategory = Field(
        description=(
            "Which stage failed. A rough hint only: the same code arrives with different categories "
            "from different tools, so never branch on this instead of on code."
        )
    )
    message: str = Field(
        description=(
            "A human-readable explanation, safe to show a user. It never contains a host path, a "
            "credential, or a provider's own error text."
        )
    )
    retryable: bool = Field(
        description=(
            "Whether repeating the identical call could succeed. True for a capacity refusal or an "
            "expired deadline; false for anything about the source or the request, where a retry "
            "will fail the same way."
        )
    )


def validate_result_state(
    *,
    status: ApplicationStatus,
    data: object | None,
    error: StructuredError | None,
) -> None:
    expected_presence = _RESULT_STATE_PRESENCE[status]
    actual_presence = (data is not None, error is not None)
    if actual_presence == expected_presence:
        return
    if status == "ok":
        raise ValueError("ok results require data and no error")
    if status == "partial":
        raise ValueError("partial results require data and an error")
    raise ValueError(f"{status} results require an error and no data")


class SourceIdentity(ContractModel):
    """Which bytes the answer is actually about, as verified rather than as requested."""

    uri: str = Field(description="The source this result describes, as workspace://inputs/<name>.")
    source_id: str = Field(
        description=(
            "Opaque, stable handle for these exact bytes. **This is the key to correlate results "
            "across tools**: audio, frames and clips taken from one source all report the same "
            "value, and it changes when the bytes change."
        )
    )
    sha256: str = Field(
        description=(
            "The checksum the server verified before reading any media, echoed back so a stored "
            "result records which bytes it came from."
        )
    )
    size_bytes: int = Field(description="How many bytes that source held.")


class ExecutionMetrics(ContractModel):
    """What the run cost. For your logs rather than your logic."""

    elapsed_ns: int = Field(ge=0, description="Wall-clock time the operation took, in nanoseconds.")


class ExecutionRef(ContractModel):
    """What produced this answer, so a stored result stays traceable to the code that made it."""

    tool_contract: str = Field(
        description=(
            "The tool and its contract version, as name@x.y.z. Caller-visible rather than "
            "bookkeeping: it scopes idempotency replay and is hashed into artifact identifiers, so "
            "a bump stops an older call replaying and renames what it produces."
        )
    )
    pipeline: str = Field(description="Which internal pipeline ran, identified for support rather than for branching.")
    configuration: str = Field(description="Which server configuration was in force, identified the same way.")
    reproducibility: Literal["deterministic", "model_bound"] = Field(
        description=(
            '"deterministic" means the same input yields the same output forever. "model_bound" '
            "means a model was involved, so the same call can answer differently if the model "
            "changes — never cache a model_bound answer as though it were a fact about the source."
        )
    )
    model_profile: str | None = Field(
        default=None,
        description=(
            "Which pinned model profile answered, present only when reproducibility is "
            "model_bound. Null for every deterministic tool."
        ),
    )


class ExternalServiceLineage(ContractModel):
    """Lineage for a call to an external service that runs no model.

    Model-backed external calls use the richer lineage models in `transcript` and `caption`,
    which additionally require model, revision, profile, and prompt identity.
    """

    contract_version: str = Field(min_length=1)
    tool_contract: str = Field(min_length=1)
    service: str = Field(min_length=1)
    service_revision: str = Field(min_length=1)


#: The envelope every result carries, as annotated types rather than as description strings.
#: Pydantic does not inherit field metadata onto a field a subclass redeclares, and every result
#: model declares its own `status`, so plain strings would leave seven models with seven chances to
#: describe the same field differently — the drift `WORKSPACE_ID_DESCRIPTION` above already exists to
#: prevent on the request side. `data` has no entry on purpose: it is the one envelope field whose
#: meaning is per-tool, and each result's own payload model is what documents it.
#:
#: **`status` names the one tool that returns `partial`, and that is deliberate.** This one string
#: reaches every tool's advertised schema, so while it said no tool returned `partial` it was a false
#: claim on nine schemas at once the moment `caption_image` landed. Naming the tool also tells a caller
#: reading `probe_video`'s schema that it will never see the value there. A second tool that returns
#: `partial` has to come back and reword this.
StatusField = Annotated[
    ApplicationStatus,
    Field(
        description=(
            "The outcome. ok carries data and no error; error carries an error and no data; "
            "cancelled carries an error with no code; partial carries data and an error together, "
            "and caption_image is the only tool that returns it, because every other tool here is "
            "all-or-nothing. Read this rather than MCP's own resultType, which reports the call as "
            "handled even when the media operation inside it failed."
        )
    ),
]
OperationIdField = Annotated[
    str,
    Field(
        description=(
            "Identifier for this one run, for correlating your logs with the server's. Not an "
            "idempotency key, and not a handle to poll: the call is finished when it returns."
        )
    ),
]
WarningsField = Annotated[
    list[str],
    Field(
        default_factory=list,
        description=(
            "Notes about a result that still succeeded — something adjusted, or a boundary that "
            "moved. Diagnostic text for a human, never a code to branch on."
        ),
    ),
]
ResultSourceField = Annotated[
    SourceIdentity | None,
    Field(
        description=(
            "Which bytes this answer is about, as verified rather than as requested. Null when the "
            "call failed before the source was read."
        )
    ),
]
ExecutionField = Annotated[
    ExecutionRef,
    Field(
        description=(
            "What produced this answer: tool contract version, pipeline, configuration, and whether "
            "the answer is reproducible. Built before the first possible failure, so even the "
            "earliest error result carries it."
        )
    ),
]
ErrorField = Annotated[
    StructuredError | None,
    Field(
        default=None,
        description="Why the call failed, or null when it did not. Branch on error.code.",
    ),
]

#: `artifacts` is a list rather than a reference, so `ArtifactRef`'s own docstring documents the item
#: and not the field. Kept as a string rather than an annotated type because the arity ceiling differs
#: per tool — `sample_frames` caps the list at 32 — and only the prose is shared.
ARTIFACTS_DESCRIPTION = (
    "Every file this call published, as references rather than bytes. Read them from your workspace "
    "directory. Empty on any outcome that published nothing, including a cancelled run: publication "
    "is atomic, so a failure leaves no half-written file behind."
)
