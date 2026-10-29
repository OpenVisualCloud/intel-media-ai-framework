import json
import re
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from publication.registry import (
    PUBLISHED_CONTRACTS,
    SCHEMA_ROOT,
    PublishedContract,
    published_schema_document,
    published_schema_path,
    published_shape_digest,
    read_shape_seals,
    reconcile_shape_seals,
    serialize_schema_document,
    write_shape_seals,
)


#: This server's own directory, for the sources this file reads out of it.
SERVER_ROOT = Path(__file__).parents[2]
#: The repository root, so a path named in a failure message reads the way a reader would type it
#: from the top of the repository — which is the only root both `src/` here and `contracts/` above
#: are under. `SCHEMA_ROOT` is imported rather than rebuilt: `publication/registry.py` owns where a
#: published document lives, and a second definition here is how the two would drift apart.
REPOSITORY_ROOT = SERVER_ROOT.parents[1]
KERNEL_FAMILIES = {
    "identity": {"SourceIdentity"},
    "time": {"SourceTimeRange", "ArtifactTimeRange"},
    "artifact": {"ArtifactRef"},
    "evidence": {"TranscriptEvidence", "FrameEvidence"},
    "provenance": {
        "ExecutionRef",
        "ExecutionMetrics",
        "ExternalExecutionLineage",
        "VisualExecutionLineage",
        "ExternalServiceLineage",
        "SummaryExecutionLineage",
    },
    "error": {"StructuredError"},
}


def _contracts_of(family: str) -> dict[str, PublishedContract]:
    return {
        contract.contract_id: contract
        for contract in PUBLISHED_CONTRACTS
        if contract.family == family
    }


def _examples_root(contract: PublishedContract) -> Path:
    return SCHEMA_ROOT / contract.family / "examples" / contract.contract_id


def test_checked_in_schemas_match_their_models() -> None:
    assert PUBLISHED_CONTRACTS, "no contract is published"
    stale: list[str] = []
    for contract in PUBLISHED_CONTRACTS:
        path = published_schema_path(contract)
        expected = serialize_schema_document(published_schema_document(contract))
        if not path.is_file():
            stale.append(f"{path.relative_to(REPOSITORY_ROOT)} is missing")
        elif path.read_text(encoding="utf-8") != expected:
            stale.append(f"{path.relative_to(REPOSITORY_ROOT)} differs from its models")
    assert not stale, "run `make export-schemas`: " + "; ".join(stale)


def test_published_schema_identifiers_are_unique_and_versioned() -> None:
    identifiers = [
        published_schema_document(contract)["$id"] for contract in PUBLISHED_CONTRACTS
    ]
    assert len(identifiers) == len(set(identifiers))
    for contract in PUBLISHED_CONTRACTS:
        # A bare integer, since the family no longer names an audience that reviews it. A version
        # that is not one is a typo, and the `$id` it produces would not match its recorded seal.
        assert contract.version.isdigit(), contract.version
        assert published_schema_path(contract).name.endswith(
            f"@{contract.version}.schema.json"
        )


def _checked_in_shape_digests() -> tuple[dict[str, str], list[str]]:
    """Digest each *checked-in* document, because that is the artifact a consumer holds."""
    digests: dict[str, str] = {}
    missing: list[str] = []
    for contract in PUBLISHED_CONTRACTS:
        path = published_schema_path(contract)
        if not path.is_file():
            missing.append(str(path.relative_to(REPOSITORY_ROOT)))
            continue
        document = json.loads(path.read_text(encoding="utf-8"))
        digests[str(document["$id"])] = published_shape_digest(document)
    return digests, missing


def test_a_published_shape_never_changes_under_an_unchanged_version() -> None:
    """A consumer cannot see a constraint that appeared under the `$id` it already holds.

    `test_checked_in_schemas_match_their_models` regenerates each document from the models, so a
    tightened model makes it *enforce* the new constraint rather than notice it — it is structurally
    incapable of catching this. This node compares the shape against a seal recorded per `$id`:
    narrowing `StructuredError.category` to fewer values under an unchanged `error@1` would change
    the verdict for a payload that validates today, and nothing in the contract identity would say so.

    The seal ledger is `contracts/media-mcp/published-shape-seals.json`, keyed by `$id` and never
    rewritten for an `$id` it already holds. A version bump therefore stays one edit — the version in
    `publication/registry.py` — because the bumped document arrives under a new, unsealed `$id` and
    the superseded seal is dropped with its deleted document. This run records those additions and
    removals, and they are committed with the regenerated documents.
    """
    digests, missing = _checked_in_shape_digests()
    assert not missing, "run `make export-schemas`: " + ", ".join(missing)
    reconciliation = reconcile_shape_seals(read_shape_seals(), digests)
    assert not reconciliation.broken, "\n" + "\n".join(
        f"{identifier} was published with shape {sealed} and now validates as {current} — bump "
        "the contract's version in publication/registry.py and re-run `make export-schemas`, or "
        "restore the published shape"
        for identifier, sealed, current in reconciliation.broken
    )
    if reconciliation.changed:
        write_shape_seals(reconciliation.seals)


def test_kernel_families_are_published() -> None:
    published = _contracts_of("media-mcp")
    assert set(published) == set(KERNEL_FAMILIES)
    for contract_id, expected_models in KERNEL_FAMILIES.items():
        assert set(published[contract_id].models) == expected_models


# Lineage that never leaves this repository: it describes one tool's own pipeline and belongs to that
# tool's result rather than to a published family a caller reads. Classifying a new lineage model is
# deliberate — the test below fails until it is either published or listed here.
PIPELINE_INTERNAL_LINEAGE = {
    "AnalysisProfileLineage",
    "AudioPipelineLineage",
    "ChunkPipelineLineage",
    "ClipPipelineLineage",
    "FramePipelineLineage",
    "ModelLineage",
    "PipelineLineage",
    # `track_objects` names a detector and a re-ID model plus its tracker, which one
    # `ExecutionRef.model_profile` cannot carry. Kept out of `provenance` so that family's sealed
    # shape does not move with one tool's lineage.
    "TrackingLineage",
    "TrackingModelLineage",
    # `run_frame_ocr` names its recogniser, alphabet, decoder and canvas; `ModelLineage` has no
    # alphabet or decoder and requires a detector threshold. Kept out of `provenance` for the same
    # reason as above.
    "OcrLineage",
}


def test_every_cross_boundary_lineage_model_is_published() -> None:
    """A lineage shape a caller receives but that we never publish is invisible to them.

    Two were added and missed once already, because the provenance family pins an exact set and so
    nothing else notices a new one.
    """
    published = {
        name
        for contract in PUBLISHED_CONTRACTS
        for name in contract.models
    }
    contracts_root = SERVER_ROOT / "src" / "media_mcp" / "contracts"
    declared = {
        match
        for path in contracts_root.glob("*.py")
        for match in re.findall(
            r"^class (\w*Lineage)\(", path.read_text(encoding="utf-8"), re.MULTILINE
        )
    }
    assert declared, "no lineage models were parsed; the naming convention changed"
    unclassified = declared - published - PIPELINE_INTERNAL_LINEAGE
    assert not unclassified, (
        "lineage models neither published nor classified as pipeline-internal: "
        + ", ".join(sorted(unclassified))
    )
    assert PIPELINE_INTERNAL_LINEAGE <= declared, (
        "PIPELINE_INTERNAL_LINEAGE names models that no longer exist: "
        + ", ".join(sorted(PIPELINE_INTERNAL_LINEAGE - declared))
    )


def test_published_schemas_forbid_unknown_fields() -> None:
    permissive: list[str] = []
    for contract in PUBLISHED_CONTRACTS:
        definitions = published_schema_document(contract)["$defs"]
        assert isinstance(definitions, dict)
        for name, definition in definitions.items():
            if definition.get("type") == "object" and definition.get(
                "additionalProperties"
            ) is not False:
                permissive.append(f"{contract.contract_id}.{name}")
    assert not permissive, "strictness lost: " + ", ".join(permissive)


def test_every_contract_publishes_valid_and_invalid_examples() -> None:
    missing: list[str] = []
    for contract in PUBLISHED_CONTRACTS:
        root = _examples_root(contract)
        for kind in ("valid", "invalid"):
            if not sorted((root / kind).glob("*.json")):
                missing.append(f"{contract.contract_id}/{kind}")
    assert not missing, "no example published for: " + ", ".join(missing)


# A JSON Schema cannot express every rule these contracts carry. Each entry below names an
# invalid example that only the Python model rejects, and why — so the list is the honest,
# machine-checked answer to "what will a schema validator alone miss?". Adding to it is a
# deliberate act; a new invalid example that is not schema-rejectable and not listed here fails.
MODEL_ONLY_INVALID_EXAMPLES: dict[str, str] = {
    "ArtifactTimeRange.end-not-after-start.json": (
        "a cross-field comparison has no JSON Schema equivalent here"
    ),
}


def _document_validator(contract: PublishedContract, model_name: str) -> Draft202012Validator:
    document = published_schema_document(contract)
    definitions = document["$defs"]
    assert isinstance(definitions, dict)
    return Draft202012Validator({"$ref": f"#/$defs/{model_name}", "$defs": definitions})


def test_published_examples_validate_against_the_published_document() -> None:
    """The document is the deliverable, so it is what the examples must be checked against.

    Validating examples only through pydantic vouches for the layer another workstream is *not*
    going to run. A valid example the document rejects, or an invalid one it accepts, means the
    published contract does not say what this repository believes it says.
    """
    errors: list[str] = []
    schema_rejected: set[str] = set()
    for contract in PUBLISHED_CONTRACTS:
        root = _examples_root(contract)
        for path in sorted(root.rglob("*.json")):
            kind = path.relative_to(root).parts[0]
            model_name = path.name.split(".", 1)[0]
            payload = json.loads(path.read_text(encoding="utf-8"))
            validator = _document_validator(contract, model_name)
            rejected = not validator.is_valid(payload)
            relative = path.relative_to(REPOSITORY_ROOT)
            if kind == "valid" and rejected:
                reasons = "; ".join(
                    error.message for error in validator.iter_errors(payload)
                )
                errors.append(f"{relative} is valid but the document rejects it: {reasons}")
            if kind == "invalid" and rejected:
                schema_rejected.add(path.name)
            if kind == "invalid" and not rejected:
                excuse = MODEL_ONLY_INVALID_EXAMPLES.get(path.name)
                if excuse is None:
                    errors.append(
                        f"{relative} is accepted by the published document; either express the "
                        "constraint on the model or record it in MODEL_ONLY_INVALID_EXAMPLES"
                    )
    assert not errors, "\n" + "\n".join(errors)
    assert schema_rejected, "no invalid example was rejected by a published document"


def test_the_uri_pattern_and_the_uri_validator_agree() -> None:
    """The published pattern must never be laxer than what this repository actually enforces.

    The pattern is a field constraint, so anything the model accepts the pattern accepted first;
    what this catches is the harmful direction — a URI the *document* blesses and the validator then
    rejects, which would tell a schema-only reader a payload is fine when this server refuses it.
    """
    from media_mcp.contracts.artifact import ArtifactRef
    from media_mcp.contracts.constraints import WORKSPACE_ARTIFACT_URI_PATTERN

    candidates = (
        "workspace://artifacts/audio/quarter-01.wav",
        "workspace://artifacts/frames/frame-7.jpg",
        "workspace://artifacts/a",
        "workspace://artifacts/../../etc/shadow",
        "workspace://artifacts/%2e%2e/escape.wav",
        "workspace://artifacts/./relative.wav",
        "workspace://artifacts/back\\slash.wav",
        "workspace://artifacts/query.wav?x=1",
        "workspace://artifacts/fragment.wav#f",
        "workspace://artifacts",
        "workspace://inputs/source.mp4",
        "file:///var/media/quarter-01.wav",
    )
    disagreements: list[str] = []
    for candidate in candidates:
        pattern_accepts = re.fullmatch(WORKSPACE_ARTIFACT_URI_PATTERN, candidate) is not None
        try:
            ArtifactRef.model_validate(
                {
                    "artifact_id": "art",
                    "uri": candidate,
                    "media_type": "audio/x-wav",
                    "size_bytes": 1,
                    "sha256": f"sha256:{'a' * 64}",
                    "source_range": {"start_ns": 0, "end_ns": 1},
                }
            )
            model_accepts = True
        except ValidationError:
            model_accepts = False
        if pattern_accepts != model_accepts:
            disagreements.append(
                f"{candidate}: pattern={pattern_accepts} model={model_accepts}"
            )
    assert not disagreements, "; ".join(disagreements)


# Two model-versus-document agreement checks used to live here — one probing named
# `model_validator` rules payload by payload, one probing a minimal `cancelled` response. Every
# subject of both was a request/response envelope of the deleted external contracts; the kernel
# families that remain carry only cross-field bounds rules, which JSON Schema cannot express and
# which `MODEL_ONLY_INVALID_EXAMPLES` above already records as deliberate divergences. Keeping
# either check with an empty subject set would read as coverage while proving nothing. Both are to
# be restored with the first inference contract that publishes a status-bearing response.
def test_the_model_only_exceptions_are_all_real() -> None:
    """A stale excuse is worse than none: it hides a constraint that has since become expressible."""
    named = {
        path.name
        for contract in PUBLISHED_CONTRACTS
        for path in _examples_root(contract).rglob("invalid/*.json")
    }
    unknown = sorted(set(MODEL_ONLY_INVALID_EXAMPLES) - named)
    assert not unknown, "MODEL_ONLY_INVALID_EXAMPLES names absent examples: " + ", ".join(unknown)

    still_needed: list[str] = []
    for contract in PUBLISHED_CONTRACTS:
        root = _examples_root(contract)
        for path in sorted(root.rglob("invalid/*.json")):
            if path.name not in MODEL_ONLY_INVALID_EXAMPLES:
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            model_name = path.name.split(".", 1)[0]
            if not _document_validator(contract, model_name).is_valid(payload):
                still_needed.append(path.name)
    assert not still_needed, (
        "these are rejected by the document and no longer need an exception: "
        + ", ".join(still_needed)
    )


def test_published_examples_agree_with_their_models() -> None:
    checked = 0
    for contract in PUBLISHED_CONTRACTS:
        root = _examples_root(contract)
        for path in sorted(root.rglob("*.json")):
            kind = path.relative_to(root).parts[0]
            model_name = path.name.split(".", 1)[0]
            assert model_name in contract.models, path.relative_to(REPOSITORY_ROOT)
            model = contract.models[model_name]
            payload = json.loads(path.read_text(encoding="utf-8"))
            if kind == "valid":
                model.model_validate(payload)
            else:
                with pytest.raises(ValidationError):
                    model.model_validate(payload)
            checked += 1
    assert checked, "no example was checked"
