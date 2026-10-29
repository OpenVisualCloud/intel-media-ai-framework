"""What an export produced, measured on the host, and what it means against the committed document.

Measure, fingerprint, compare, propose. Nothing here publishes or installs anything: a candidate that
matches its committed document is handed to `preparation`, and one that does not becomes a proposal a
human reads.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from pydantic import ValidationError

from media_mcp.paths import contained_regular_file
from media_mcp.pipelines import models as profile_contract
from media_mcp.pipelines.models import (
    THRESHOLD_ROLES,
    DynamicInputShape,
    ModelFingerprint,
    ModelProfile,
    StaticInputShape,
)

from acquisition.catalog import document_path, pinned_compatibility
from acquisition.descriptions import ModelDescription
from acquisition.recipes import AcquisitionRecipe, ProfileDraft
from acquisition.verification import sha256_file


@dataclass(frozen=True)
class CandidateFile:
    role: str
    source: Path
    #: Cache-relative destination, taken from the committed document where there is one.
    path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class Candidate:
    files: tuple[CandidateFile, ...]
    fingerprint: ModelFingerprint
    input: StaticInputShape | DynamicInputShape


def model_fingerprint_digest(description: ModelDescription) -> str:
    """The canonical digest recorded as `ModelFingerprint.digest`.

    Sorted keys and separator-tight JSON are what make it reproducible; list order is preserved,
    because the order of a network's ports is part of what it is. It lives on this side of the
    boundary because nothing in the runtime computes it: a committed document carries the digest, and
    the only thing that ever recomputes one is an acquisition a human then compares against.
    """
    canonical = json.dumps(description.fingerprinted(), sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()


def candidate_files(
    recipe: AcquisitionRecipe, committed: ModelProfile | None, produced: Path
) -> tuple[CandidateFile, ...]:
    """Locate the exported network and weights and measure them, on the host."""
    return tuple(
        measured_file(role, single_file(produced, suffix, recipe.profile_id), recipe, committed)
        for role, suffix in NETWORK_SUFFIXES
    )


#: The network and weights of an OpenVINO IR, by the suffix each is found under.
NETWORK_SUFFIXES = (("network", ".xml"), ("weights", ".bin"))


def single_file(directory: Path, suffix: str, subject: str) -> Path:
    """The one file in `directory` with `suffix`, or a refusal naming how many there were.

    Recipe-free, so the operator path and the export path share one rule for finding a network.
    """
    matches = sorted(directory.glob(f"*{suffix}"))
    if len(matches) != 1:
        raise RuntimeError(
            f"{subject}: expected exactly one {suffix} in {directory}, found {len(matches)}"
        )
    return matches[0]


def measured_file(
    role: str, source: Path, recipe: AcquisitionRecipe, committed: ModelProfile | None
) -> CandidateFile:
    """One produced file, measured on the host and given its cache-relative destination.

    The destination comes from the committed document wherever there is one, so a layout a human
    chose survives; a profile being proposed for the first time gets one under its own identifier.
    """
    destinations = (
        {file_spec.role: file_spec.path for file_spec in committed.files}
        if committed is not None
        else {}
    )
    return measure(role, source, destinations.get(role, f"{recipe.profile_id}/{source.name}"))


def measure(role: str, source: Path, path: str) -> CandidateFile:
    """One file's size and SHA-256, measured on the host, recorded under cache-relative `path`."""
    return CandidateFile(
        role=role,
        source=source,
        path=path,
        size_bytes=source.stat().st_size,
        sha256=sha256_file(source),
    )


def candidate_fingerprint(description: ModelDescription) -> ModelFingerprint:
    """The durable pin, recorded exactly as the network declares it.

    Labels are split on spaces because that is how DL Streamer reads the same string, and they are
    not normalised: the recorded order is what the field exists to check.
    """
    return ModelFingerprint(
        digest=model_fingerprint_digest(description),
        model_type=description.model_info.get("model_type"),
        labels=description.model_info.get("labels", "").split(),
    )


def candidate_input(
    recipe: AcquisitionRecipe, committed: ModelProfile | None, description: ModelDescription
) -> StaticInputShape | DynamicInputShape:
    """Whether the network's spatial dimensions are static, from its own reported input shape.

    A dynamic width is what forbids a model-proc, so this decision is the one that decides whether
    the proposed profile may carry one at all.
    """
    layout, color_order = _declared_geometry(recipe, committed)
    return measured_input(description, layout, color_order)


def measured_input(
    description: ModelDescription, layout: str, color_order: str
) -> StaticInputShape | DynamicInputShape:
    """The input shape the network reports, under a layout and colour order a human decided."""
    dimensions = _spatial_dimensions(description, layout)
    if dimensions is None:
        return DynamicInputShape(kind="dynamic", layout=layout, color_order=color_order)
    height, width = dimensions
    return StaticInputShape(
        kind="static",
        width=width,
        height=height,
        layout=layout,
        color_order=color_order,
    )


def _declared_geometry(
    recipe: AcquisitionRecipe, committed: ModelProfile | None
) -> tuple[str, str]:
    """`(layout, color_order)` from the committed document where there is one, else from the draft.

    The document owns them once it exists — which is why the recipe contract says a committed
    profile's recipe carries no draft at all — and reading them from the recipe regardless is what
    made a draft-less recipe unable to install. `layout` is also what the spatial-dimension read
    indexes by, so a recipe copy free to drift from the document would not fail: it would record
    transposed geometry in a proposal a human then commits.
    """
    if committed is not None:
        return committed.input.layout, committed.input.color_order
    draft = required_draft(recipe)
    return draft.layout, draft.color_order


def required_draft(recipe: AcquisitionRecipe) -> ProfileDraft:
    """The draft a first proposal cannot do without, since no committed document carries it yet.

    Role, licence terms and `pin` are decisions rather than measurements, and a profile that has none
    recorded anywhere is one this package must refuse rather than invent values for. Public because
    the derivation phase asks the same question about the same recipe, and one rule with two spellings
    is one rule that can answer differently.
    """
    if recipe.draft is None:
        raise RuntimeError(
            f"{recipe.profile_id}: a first proposal needs the recipe's draft fields, because no "
            "committed profile document carries them yet"
        )
    return recipe.draft


def _spatial_dimensions(description: ModelDescription, layout: str) -> tuple[int, int] | None:
    """`(height, width)` where both are static, else `None`.

    Which axis is which comes from the declared layout rather than from an assumed order, and a
    single input is required: a network with several has no one input geometry to record. Measured
    shapes read `[1,3,640,640]` for an Open Model Zoo IR and `[?,3,?,?]` for an Ultralytics export.
    """
    if len(description.inputs) != 1 or not {"H", "W"} <= set(layout):
        return None
    parts = [part.strip() for part in description.inputs[0].partial_shape.strip("[]").split(",")]
    if len(parts) != len(layout):
        return None
    height, width = parts[layout.index("H")], parts[layout.index("W")]
    if not (height.isdigit() and width.isdigit()):
        return None
    return int(height), int(width)


def divergence(committed: ModelProfile, candidate: Candidate) -> list[str]:
    """Every recorded value that moved between the committed document and this export.

    The file hashes and the fingerprint are both compared: the hashes are what the runtime verifies
    before every call, and the fingerprint is what tells a human whether a hash moving means a
    rebuild or a different model.
    """
    reported: list[str] = []
    recorded = {file_spec.role: file_spec for file_spec in committed.files}
    for file_spec in candidate.files:
        expected = recorded.get(file_spec.role)
        if expected is None:
            reported.append(f"{file_spec.role} is not recorded in the committed profile")
            continue
        if expected.size_bytes != file_spec.size_bytes:
            reported.append(
                f"{file_spec.role} size_bytes {expected.size_bytes} -> {file_spec.size_bytes}"
            )
        if expected.sha256 != file_spec.sha256:
            reported.append(f"{file_spec.role} sha256 {expected.sha256} -> {file_spec.sha256}")
    reported.extend(_fingerprint_divergence(committed.fingerprint, candidate.fingerprint))
    return reported


def _fingerprint_divergence(
    committed: ModelFingerprint, candidate: ModelFingerprint
) -> list[str]:
    return [
        f"fingerprint.{field} {getattr(committed, field)!r} -> {getattr(candidate, field)!r}"
        for field in ("digest", "model_type", "labels")
        if getattr(committed, field) != getattr(candidate, field)
    ]


def proposed_profile(
    recipe: AcquisitionRecipe, candidate: Candidate, committed: ModelProfile | None
) -> ModelProfile:
    """Draft the document a human would commit, validated through the runtime's own contract."""
    return ModelProfile.model_validate(
        {
            "profile_id": recipe.profile_id,
            # A divergence under an unchanged identifier is resolved by the next version, because
            # the runtime selects a profile by identifier *and* version.
            "profile_version": (
                recipe.profile_version if committed is None else committed.profile_version + 1
            ),
            **_declared_decisions(recipe, committed),
            "files": [
                {
                    "role": file_spec.role,
                    "path": file_spec.path,
                    "size_bytes": file_spec.size_bytes,
                    "sha256": file_spec.sha256,
                }
                for file_spec in candidate.files
            ],
            # Never inferred from the export: a model-proc is a human decision about post-processing,
            # and an export that carries its own `rt_info` is refused one outright. So it comes from
            # the committed document or the recipe's draft, and is absent where neither names one.
            "model_proc": _declared_model_proc(recipe, committed),
            "input": candidate.input.model_dump(),
            "fingerprint": candidate.fingerprint.model_dump(),
            "compatibility": pinned_compatibility().model_dump(),
        }
    )


def _declared_decisions(
    recipe: AcquisitionRecipe, committed: ModelProfile | None
) -> dict[str, object]:
    """Every proposed field that is a decision rather than a measurement of the exported bytes.

    From the committed document wherever one exists, and only otherwise from the recipe's draft. That
    order is the contract's: the document owns these once it is committed, which is what lets a recipe
    drop its draft instead of keeping a second copy of the same seven decisions.
    """
    if committed is not None:
        return {
            "role": committed.role,
            "model_family": committed.model_family,
            "precision": committed.precision,
            "source": committed.source.model_dump(),
            "inference": committed.inference.model_dump(),
            "pin": committed.pin,
        }
    draft = required_draft(recipe)
    return {
        "role": draft.role,
        "model_family": draft.model_family,
        "precision": draft.precision,
        "source": draft.upstream.model_dump(),
        "inference": {
            "device": "CPU",
            "preprocessing_backend": draft.preprocessing_backend or "auto",
            "batch_size": 1,
            "inference_interval": 1,
            # A starting point for the human reviewing the proposal, and absent where the role's
            # element reads none.
            "threshold": 0.5 if draft.role in THRESHOLD_ROLES else None,
            "precision_hint": draft.precision_hint,
        },
        "pin": draft.pin,
    }


def _declared_model_proc(
    recipe: AcquisitionRecipe, committed: ModelProfile | None
) -> dict[str, str] | None:
    """The committed document's model-proc, else the draft's, hashed from the vendored file.

    A divergence proposal keeps the committed one, because the successor is the same profile with
    moved bytes and dropping it would draft a recogniser with no alphabet. A draft's is hashed here
    rather than written down twice, so the proposal records the bytes a human vendored.
    """
    if committed is not None:
        return None if committed.model_proc is None else committed.model_proc.model_dump()
    relative = required_draft(recipe).model_proc
    if relative is None:
        return None
    try:
        vendored = contained_regular_file(
            profile_contract.profiles_directory(), relative, kind="model-proc"
        )
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"{recipe.profile_id}: the draft's model_proc {relative} is not a file vendored under "
            f"{profile_contract.profiles_directory()} ({error})"
        ) from error
    return {"path": relative, "sha256": sha256_file(vendored)}


def _validated_proposal(
    recipe: AcquisitionRecipe, candidate: Candidate, committed: ModelProfile | None
) -> ModelProfile:
    """The proposal, or a refusal naming why the committed decisions cannot describe this candidate.

    The one combination measured is a committed model-proc kept for an export whose input became
    dynamic, which the contract refuses because `gvadetect` does. The successor then needs a human
    decision about post-processing, not a draft with the model-proc silently dropped.
    """
    try:
        return proposed_profile(recipe, candidate, committed)
    except ValidationError as error:
        raise RuntimeError(
            f"{recipe.profile_id}: no proposal was written, because the committed document's "
            "decisions, its model-proc and inference settings included, cannot describe this "
            f"candidate: {error.errors()[0]['msg']}. Decide the successor's post-processing and "
            "commit its document by hand"
        ) from error


def propose(
    recipe: AcquisitionRecipe,
    candidate: Candidate,
    committed: ModelProfile | None,
    reported: list[str],
    build_root: Path,
) -> Path:
    """Write the proposal into the build root, publishing and installing nothing.

    Into the ignored build root rather than beside the committed documents, which are package data:
    a draft written there travels in the Docker build context, and its exclusion from the wheel would
    rest on nothing but the build backend honouring `.gitignore`. The build root is already ignored,
    already excluded from the build context, and already where the export scratch this draft describes
    lives. The path is printed, because a human has to read it, promote it, and commit it.
    """
    # Printed before the draft is built, because a successor the contract refuses is still a
    # divergence a human has to read: losing it behind the validation error hides what moved.
    if committed is None:
        print(f"{recipe.profile_id} has no committed profile document")
    for line in reported:
        print(f"  {recipe.profile_id} diverges: {line}")
    profile = _validated_proposal(recipe, candidate, committed)
    destination = (
        build_root / "proposals" / f"{recipe.profile_id}-v{profile.profile_version}.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(profile.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
    )
    print(f"proposed {destination} — nothing was published and nothing was installed")
    # Named explicitly, because this draft's filename carries the version and the committed document's
    # must not: promoted under its own name it would leave two documents for one profile, a
    # by-identifier read that still returns the old one, and a promotion that changed nothing.
    print(f"  promote it by committing it as {document_path(recipe.profile_id)}")
    return destination
