"""The schemas this repository publishes so a caller can read what its tools return.

One family lives here: the contract shapes this repository owns and defines. There is no family of
APIs assumed on another team's behalf — this server calls one inference endpoint and stores nothing,
so the only published shapes are its own.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel
from pydantic.json_schema import models_json_schema
from pydantic_core import PydanticUndefined

from media_mcp.contracts.artifact import ArtifactRef, SourceTimeRange
from media_mcp.contracts.caption import VisualExecutionLineage
from media_mcp.contracts.common import (
    ExecutionMetrics,
    ExecutionRef,
    ExternalServiceLineage,
    SourceIdentity,
    StructuredError,
)
from media_mcp.contracts.summary import SummaryExecutionLineage
from media_mcp.contracts.frames import FrameEvidence
from media_mcp.contracts.transcript import (
    ArtifactTimeRange,
    ExternalExecutionLineage,
    TranscriptEvidence,
)


SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
#: `contracts/` at the repository root, not a directory inside this server. A published contract is
#: the repository's interface and is read by components that never import this package, so it lives
#: where a reader looks for an interface rather than inside the implementation that generates it.
#: This server still owns every document under it — nothing else writes there.
SCHEMA_ROOT = Path(__file__).parents[3] / "contracts"
#: Inside the family directory, so `contracts/media-mcp/` is self-contained: the documents, their
#: examples, the ledger that seals them, and the README that explains all three.
SHAPE_SEAL_PATH = SCHEMA_ROOT / "media-mcp" / "published-shape-seals.json"
ContractFamily = Literal["media-mcp"]


@dataclass(frozen=True)
class PublishedContract:
    """One published document: a named set of models at one contract version."""

    contract_id: str
    version: str
    family: ContractFamily
    title: str
    summary: str
    models: Mapping[str, type[BaseModel]]
    operations: Mapping[str, Mapping[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._validate_declared_version()
        for name, model in self.models.items():
            if name != model.__name__:
                raise ValueError(
                    f"{self.contract_id} publishes {model.__name__} under the name {name}"
                )
        for operation, roles in self.operations.items():
            for role, model_name in roles.items():
                if model_name not in self.models:
                    raise ValueError(
                        f"{self.contract_id}.{operation}.{role} names the unpublished "
                        f"model {model_name}"
                    )

    def _validate_declared_version(self) -> None:
        """Refuse to publish a document whose version disagrees with the models it contains.

        A contract that pins its version in a `contract_version` literal must be published under
        that same version. Publishing the model set under a different one would produce a document
        that contradicts itself, and nothing else would notice. No kernel family carries such a
        literal today, so this guard is dormant until a versioned request/response pair returns.
        """
        for name, model in self.models.items():
            field = model.model_fields.get("contract_version")
            if field is None:
                continue
            # A response pins its version in the annotation with no default, and the response is
            # what an implementer generates from — so reading only the default would skip exactly
            # the half of each contract that matters most.
            pinned = (
                field.default
                if field.default is not PydanticUndefined
                else next(iter(get_args(field.annotation)), None)
            )
            if pinned is not None and pinned != self.version:
                raise ValueError(
                    f"{self.contract_id}@{self.version} publishes {name}, which pins {pinned}"
                )


def published_schema_path(contract: PublishedContract) -> Path:
    return SCHEMA_ROOT / contract.family / (
        f"{contract.contract_id}@{contract.version}.schema.json"
    )


def published_schema_document(contract: PublishedContract) -> dict[str, object]:
    _, definitions = models_json_schema(
        [(model, "validation") for model in contract.models.values()],
        ref_template="#/$defs/{model}",
    )
    metadata: dict[str, object] = {
        "family": contract.family,
        "version": contract.version,
        "entry_points": {
            name: f"#/$defs/{name}" for name in sorted(contract.models)
        },
    }
    if contract.operations:
        metadata["operations"] = {
            operation: dict(roles) for operation, roles in contract.operations.items()
        }
    return {
        "$schema": SCHEMA_DIALECT,
        "$id": f"urn:imf:media-mcp:{contract.contract_id}:{contract.version}",
        "title": contract.title,
        "description": contract.summary,
        "x-media-mcp-contract": metadata,
        **definitions,
    }


def serialize_schema_document(document: Mapping[str, object]) -> str:
    return json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


# Keywords a validator never reads. A prose edit to a model docstring must not be mistaken for a
# shape change, or the seal below would demand a version bump for a comment.
_ANNOTATION_KEYWORDS = frozenset({"title", "description", "examples", "$comment"})
# Keywords whose value maps arbitrary *names* to subschemas, so their keys are field names rather
# than JSON Schema keywords and must never be stripped as annotations.
_SCHEMA_MAP_KEYWORDS = frozenset({"$defs", "properties", "patternProperties", "dependentSchemas"})


def _constraints_of(schema: object) -> object:
    if isinstance(schema, list):
        return [_constraints_of(item) for item in schema]
    if not isinstance(schema, Mapping):
        return schema
    stripped: dict[str, object] = {}
    for keyword, value in schema.items():
        if keyword in _ANNOTATION_KEYWORDS:
            continue
        if keyword in _SCHEMA_MAP_KEYWORDS and isinstance(value, Mapping):
            stripped[keyword] = {name: _constraints_of(sub) for name, sub in value.items()}
        else:
            stripped[keyword] = _constraints_of(value)
    return stripped


def published_shape_constraints(document: Mapping[str, object]) -> object:
    """The part of a published document a validator's verdict depends on.

    Everything outside `$defs` is contract identity and prose; inside it, annotations are dropped so
    the projection changes exactly when the set of payloads the document accepts changes.
    """
    return _constraints_of(document.get("$defs", {}))


def published_shape_digest(document: Mapping[str, object]) -> str:
    canonical = json.dumps(
        published_shape_constraints(document),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ShapeSealReconciliation:
    """What a set of recorded seals says about the shapes currently checked in."""

    recorded: Mapping[str, str]
    seals: Mapping[str, str]
    broken: tuple[tuple[str, str, str], ...]

    @property
    def changed(self) -> bool:
        """Whether the recorded seals need rewriting — only ever to add or drop an `$id`."""
        return not self.broken and dict(self.seals) != dict(self.recorded)


def reconcile_shape_seals(
    recorded: Mapping[str, str], current: Mapping[str, str]
) -> ShapeSealReconciliation:
    """Seal each published `$id` to one shape, for as long as that `$id` is published.

    A recorded seal is never rewritten: a shape that changed under an unchanged `$id` is reported as
    broken, because that is the change a consumer holding the old document cannot see. An `$id` that
    is not yet sealed is new — a version bump produces one — and an `$id` that is no longer published
    is dropped along with its document, so bumping a version needs no second edit here.
    """
    broken = tuple(
        (identifier, recorded[identifier], digest)
        for identifier, digest in sorted(current.items())
        if identifier in recorded and recorded[identifier] != digest
    )
    return ShapeSealReconciliation(
        recorded=recorded,
        seals={
            identifier: recorded.get(identifier, digest)
            for identifier, digest in sorted(current.items())
        },
        broken=broken,
    )


def read_shape_seals(path: Path = SHAPE_SEAL_PATH) -> dict[str, str]:
    if not path.is_file():
        return {}
    recorded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(recorded, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in recorded.items()
    ):
        raise ValueError(f"{path} is not a mapping of contract identifier to shape digest")
    return recorded


def write_shape_seals(seals: Mapping[str, str], path: Path = SHAPE_SEAL_PATH) -> None:
    document = json.dumps(dict(sorted(seals.items())), indent=2, ensure_ascii=False) + "\n"
    path.write_text(document, encoding="utf-8")


_KERNEL_SUMMARY = (
    "A contract family this repository owns, published so a caller can read what its tools return. "
    "Every field traces to a requirement rather than to convenience."
)

PUBLISHED_CONTRACTS: tuple[PublishedContract, ...] = (
    PublishedContract(
        contract_id="identity",
        version="1",
        family="media-mcp",
        title="Source identity",
        summary=(
            f"{_KERNEL_SUMMARY} A source is identified by its controlled URI, a stable "
            "identifier, and the checksum that was verified before any media was read."
        ),
        models={"SourceIdentity": SourceIdentity},
    ),
    PublishedContract(
        contract_id="time",
        version="1",
        family="media-mcp",
        title="Media time ranges",
        summary=(
            f"{_KERNEL_SUMMARY} Time is integer nanoseconds in half-open ranges, and the "
            "time domain is always explicit: a source range and an artifact-relative range "
            "are different types so neither can be substituted for the other."
        ),
        models={
            "SourceTimeRange": SourceTimeRange,
            "ArtifactTimeRange": ArtifactTimeRange,
        },
    ),
    PublishedContract(
        contract_id="artifact",
        version="1",
        family="media-mcp",
        title="Artifact reference",
        summary=(
            f"{_KERNEL_SUMMARY} Derived media travels as an immutable checksum-bearing "
            "reference with its media type, size, and applicable source range. Bytes are "
            "never embedded in a result."
        ),
        models={"ArtifactRef": ArtifactRef},
    ),
    PublishedContract(
        contract_id="evidence",
        version="1",
        family="media-mcp",
        title="Evidence references",
        summary=(
            f"{_KERNEL_SUMMARY} Evidence says what supports an observation and is never "
            "interchangeable with lineage, which says how the observation was produced."
        ),
        models={
            "TranscriptEvidence": TranscriptEvidence,
            "FrameEvidence": FrameEvidence,
        },
    ),
    PublishedContract(
        contract_id="provenance",
        version="1",
        family="media-mcp",
        title="Execution lineage",
        summary=(
            f"{_KERNEL_SUMMARY} Lineage identifies the tool contract, pipeline or external "
            "tool, configuration, model profile, and prompt profile that produced a result, "
            "and states whether the result is deterministic or model-bound. "
            "`ExternalExecutionLineage` declares itself model-bound and admits a null model "
            "revision, because the transcription route reports none and a synthesized one is "
            "worse than an absent one for the consumer who keys re-embedding on it."
        ),
        models={
            "ExecutionRef": ExecutionRef,
            "ExecutionMetrics": ExecutionMetrics,
            "ExternalExecutionLineage": ExternalExecutionLineage,
            "VisualExecutionLineage": VisualExecutionLineage,
            "ExternalServiceLineage": ExternalServiceLineage,
            "SummaryExecutionLineage": SummaryExecutionLineage,
        },
    ),
    PublishedContract(
        contract_id="error",
        version="1",
        family="media-mcp",
        title="Structured error",
        summary=(
            f"{_KERNEL_SUMMARY} Every failure carries a registered code, a category, a "
            "policy-safe message, and whether a retry could succeed. Cancellation is a "
            "status and carries no code. The category is one of the seven the failure "
            "registry uses, so an unrecognised category is rejected rather than carried into "
            "evidence."
        ),
        models={"StructuredError": StructuredError},
    ),
)
