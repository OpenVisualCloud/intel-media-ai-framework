# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Describe an operator's own model and write the operator profile document the server installs.

The operator tier exists so a deployment can swap a tool's model without a commit or an image rebuild:
the operator puts the bytes in the model cache, this module measures them and writes a document into
the operator profile root, and the server installs it on its next start. Nothing here reaches the
network, and nothing here is a committed profile: the document records `pin: operator_supplied`, its
hashes come from the operator's own bytes, and no human of this repository reviews it.

What the module *can* promise is that the document says exactly what the bytes are. Sizes and hashes are
measured on the host, the network describes itself through the pinned image's OpenVINO with networking
off, and the identifier is derived from the document's content by the runtime's own rule, so one
identifier is pinned to these bytes by a 64-bit content digest. Decisions no measurement supplies —
layout, colour order, provider and licence — are the operator's, and default to a value that says nobody stated them.

It is built from the recipe-free helpers in `candidates` rather than from `proposed_profile`, because an
operator model has no recipe and inventing one would claim provenance the document cannot have.
"""

import json
import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath

from acquisition.candidates import (
    NETWORK_SUFFIXES,
    CandidateFile,
    candidate_fingerprint,
    measure,
    measured_input,
    single_file,
)
from acquisition.catalog import pinned_compatibility
from acquisition.containers import describe_network
from media_mcp.assets.admission import ExternalAssetVerifier, create_published_directory
from media_mcp.configuration import MODEL_CACHE_ROOT, OPERATOR_PROFILE_ROOT
from media_mcp.paths import PUBLISHED_FILE_MODE, contained_regular_file
from media_mcp.pipelines.models import (
    OPERATOR_NAME,
    SIDECAR_MODEL_TYPES,
    SIDECAR_NAME,
    THRESHOLD_ROLES,
    DynamicInputShape,
    ImageProfileRole,
    ModelCompatibility,
    ModelFingerprint,
    StaticInputShape,
    operator_model_proc_path,
    operator_profile_id,
    operator_root_conflict,
    threshold_problem,
    validated_operator_profile,
)

#: What a decision nobody made is recorded as, rather than a plausible-looking guess.
NOT_STATED = "not stated by the operator"
#: The threshold a threshold role starts at when the operator names none, as a first proposal does.
DEFAULT_THRESHOLD = 0.5


@dataclass(frozen=True)
class OperatorModel:
    """The operator's decisions about one model: everything the document records that bytes cannot say."""

    name: str
    role: ImageProfileRole
    #: Defaults to `name`.
    model_family: str | None = None
    precision: str = NOT_STATED
    layout: str = "NCHW"
    color_order: str = "BGR"
    provider: str = NOT_STATED
    revision: str = NOT_STATED
    license: str = NOT_STATED
    license_url: str = NOT_STATED
    model_card_url: str = NOT_STATED
    #: Defaults to `DEFAULT_THRESHOLD` for a threshold role; a role without one records none.
    threshold: float | None = None
    #: A host file, stored content-addressed under the operator root.
    model_proc: Path | None = None


def describe_model(model: OperatorModel, *, cache_root: Path, directory: str, output_root: Path) -> Path:
    """Measure the model in `cache_root/directory`, write its document, and return the document's path.

    Refuses before writing anything where the document would install and then fail silently, and
    refuses to overwrite a different document; writing the same content again is a no-op.
    """
    _refuse_undescribable_decisions(model, cache_root=cache_root, output_root=output_root)
    files = measured_files(cache_root, directory)
    description = describe_network(files[0].source)
    fingerprint = candidate_fingerprint(description)
    _refuse_a_missing_sidecar(fingerprint, files)
    model_proc = None if model.model_proc is None else _read_regular_file(model.model_proc)
    model_proc_sha256 = None if model_proc is None else sha256(model_proc).hexdigest()
    content = operator_content(
        model,
        files,
        measured_input(description, model.layout, model.color_order),
        fingerprint,
        model_proc_sha256=model_proc_sha256,
    )
    profile_id = operator_profile_id(model.name, content)
    text = json.dumps({"profile_id": profile_id, **content}, indent=2) + "\n"
    validated_operator_profile(
        f"{profile_id}.json", text, compatibility=ModelCompatibility.model_validate(content["compatibility"])
    )
    destination = output_root / f"{profile_id}.json"
    # Checked before the model-proc is stored, so a refusal leaves the operator root as it was.
    _refuse_a_different_file(destination, _existing(destination), text.encode("utf-8"))
    if model_proc is not None and model_proc_sha256 is not None:
        _publish(output_root / operator_model_proc_path(model_proc_sha256), model_proc)
    written = _publish(destination, text.encode("utf-8"))
    _report(profile_id, destination, written, cache_root=cache_root, output_root=output_root)
    return destination


def _refuse_undescribable_decisions(model: OperatorModel, *, cache_root: Path, output_root: Path) -> None:
    """Refusals that need no measurement, made before the describe container ever starts."""
    if OPERATOR_NAME.fullmatch(model.name) is None:
        raise RuntimeError(f"--name matches {OPERATOR_NAME.pattern}, not {model.name!r}")
    problem = threshold_problem(model.threshold)
    if problem is not None:
        raise RuntimeError(f"--threshold {problem.removeprefix('records threshold ')}")
    # The server's own overlap rule, so this cannot write a root the server then refuses to start with.
    conflict = operator_root_conflict(output_root, {"--cache-root": cache_root})
    if conflict is not None:
        raise RuntimeError(f"--output-root {conflict}")


def measured_files(cache_root: Path, directory: str) -> tuple[CandidateFile, ...]:
    """The network, its same-stem weights, and `metadata.yaml` where present, measured on the host.

    `directory` is cache-relative, because that is how the document records the files and how the
    server's read-only mount finds them; the network comes first.
    """
    relative = PurePosixPath(directory)
    resolved = _contained_directory(cache_root, relative)
    network, weights = (single_file(resolved, suffix, f"{cache_root / relative}") for _, suffix in NETWORK_SUFFIXES)
    if network.stem != weights.stem:
        raise RuntimeError(
            f"{network.name} and {weights.name} do not share a stem, and OpenVINO finds the weights "
            "by the network's name"
        )
    names = [("network", network.name), ("weights", weights.name)]
    if (resolved / SIDECAR_NAME).exists():
        names.append(("metadata", SIDECAR_NAME))
    return tuple(
        measure(
            role,
            contained_regular_file(cache_root, str(relative / name), kind="model"),
            str(relative / name),
        )
        for role, name in names
    )


def operator_content(
    model: OperatorModel,
    files: tuple[CandidateFile, ...],
    measured: StaticInputShape | DynamicInputShape,
    fingerprint: ModelFingerprint,
    *,
    model_proc_sha256: str | None,
) -> dict[str, object]:
    """The document without its identifier, which is derived from exactly this content."""
    return {
        "profile_version": 1,
        "role": model.role,
        "model_family": model.model_family or model.name,
        "precision": model.precision,
        "source": {
            "provider": model.provider,
            "revision": model.revision,
            "license": model.license,
            "license_url": model.license_url,
            "model_card_url": model.model_card_url,
        },
        "files": [
            {
                "role": file_spec.role,
                "path": file_spec.path,
                "size_bytes": file_spec.size_bytes,
                "sha256": file_spec.sha256,
            }
            for file_spec in files
        ],
        "model_proc": (
            None
            if model_proc_sha256 is None
            else {"path": operator_model_proc_path(model_proc_sha256), "sha256": model_proc_sha256}
        ),
        "input": measured.model_dump(mode="json"),
        "fingerprint": fingerprint.model_dump(mode="json"),
        "inference": {
            "device": "CPU",
            "preprocessing_backend": "auto",
            "batch_size": 1,
            "inference_interval": 1,
            "threshold": _threshold(model),
            "precision_hint": None,
        },
        "compatibility": pinned_compatibility().model_dump(mode="json"),
        "pin": "operator_supplied",
    }


def _threshold(model: OperatorModel) -> float | None:
    # A role whose element reads no threshold keeps whatever the operator passed, so the contract's
    # own validator refuses it with its reason rather than this module dropping it silently.
    if model.role in THRESHOLD_ROLES and model.threshold is None:
        return DEFAULT_THRESHOLD
    return model.threshold


def _contained_directory(cache_root: Path, relative: PurePosixPath) -> Path:
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError(f"--directory is relative to the model cache {cache_root}, not {relative}")
    root = cache_root.resolve(strict=True)
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_dir():
        raise RuntimeError(f"{relative} is not a directory inside the model cache {cache_root}")
    return resolved


def _refuse_a_missing_sidecar(fingerprint: ModelFingerprint, files: tuple[CandidateFile, ...]) -> None:
    if fingerprint.model_type in SIDECAR_MODEL_TYPES and all(file_spec.role != "metadata" for file_spec in files):
        raise RuntimeError(
            f"the network declares model_type={fingerprint.model_type}, which DL Streamer translates "
            f"only by reading {SIDECAR_NAME} beside it; put the export's {SIDECAR_NAME} in the same "
            "directory, or every call would report no detections"
        )


def _read_regular_file(path: Path) -> bytes:
    with ExternalAssetVerifier.open_regular_file(path.resolve(strict=True)) as source:
        return source.read()


def _existing(destination: Path) -> bytes | None:
    try:
        with ExternalAssetVerifier.open_regular_file(destination) as source:
            return source.read()
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        raise RuntimeError(f"{destination} exists and is not a regular file: {error}") from error


def _refuse_a_different_file(destination: Path, existing: bytes | None, payload: bytes) -> None:
    if existing is not None and existing != payload:
        raise RuntimeError(
            f"{destination} already holds different content; refusing to overwrite it. A document "
            "whose content differs from its name is refused by the server too, so remove it first"
        )


def _publish(destination: Path, payload: bytes) -> bool:
    """Name `payload` at `destination` at the published mode; `False` where it is already there.

    Staged under a temporary name and linked into place, so a reader never sees a partial file and an
    existing name is never replaced: `link` refuses one that appeared since the check.
    """
    existing = _existing(destination)
    _refuse_a_different_file(destination, existing, payload)
    if existing == payload:
        return False
    create_published_directory(destination.parent)
    staging = destination.with_name(f".{destination.name}.{os.getpid()}.staging")
    descriptor = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as sink:
            os.fchmod(sink.fileno(), PUBLISHED_FILE_MODE)
            sink.write(payload)
            sink.flush()
            os.fsync(sink.fileno())
        os.link(staging, destination)
    finally:
        staging.unlink(missing_ok=True)
    return True


def _report(profile_id: str, destination: Path, written: bool, *, cache_root: Path, output_root: Path) -> None:
    print(f"wrote {destination}" if written else f"unchanged: {destination} already holds this document")
    print(f"operator profile {profile_id} version 1")
    print(
        f"restart the server with {MODEL_CACHE_ROOT}={cache_root} and "
        f"{OPERATOR_PROFILE_ROOT}={output_root} to install it; callers select it by that identifier "
        "and version"
    )
