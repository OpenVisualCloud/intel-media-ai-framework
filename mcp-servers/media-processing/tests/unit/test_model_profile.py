# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=too-many-lines  # one table of the profile contract's cases, kept in one module

import hashlib
import json
import os
import stat
from http.client import HTTPMessage
from io import BytesIO
from pathlib import Path
from typing import Any, cast
from urllib.request import HTTPRedirectHandler, Request

import pytest
from pydantic import ValidationError

from acquisition import direct
from acquisition.candidates import model_fingerprint_digest
from acquisition.descriptions import ModelDescription, ModelPortDescription
from media_mcp import paths
from media_mcp.pipelines import models
from media_mcp.pipelines.models import (
    InstalledProfiles,
    ModelProfile,
    ModelProfileError,
    ModelProfileResolver,
    profiles_directory,
)

REPOSITORY_ROOT = Path(__file__).parents[2]


class _StubResponse(BytesIO):
    """The minimum `urlopen` result acquisition uses: a readable stream with a final URL."""

    def __init__(self, content: bytes, url: str) -> None:
        super().__init__(content)
        self.url = url

    def __enter__(self) -> "_StubResponse":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def test_safe_model_path_allows_contained_symlink_to_regular_file(
    tmp_path: Path,
) -> None:
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    target = cache_root / "model.bin"
    target.write_bytes(b"model")
    link = cache_root / "current.bin"
    link.symlink_to(target)

    assert ModelProfileResolver._safe_path(cache_root, link.name) == target


@pytest.mark.security
def test_safe_model_path_rejects_escaping_symlink(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"model")
    link = cache_root / "escape.bin"
    link.symlink_to(outside)

    with pytest.raises(ValueError):
        ModelProfileResolver._safe_path(cache_root, link.name)


@pytest.mark.security
@pytest.mark.parametrize("kind", ["directory", "fifo"])
def test_safe_model_path_rejects_non_regular_file(tmp_path: Path, kind: str) -> None:
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    candidate = cache_root / kind
    if kind == "directory":
        candidate.mkdir()
    else:
        os.mkfifo(candidate)

    with pytest.raises(ValueError, match="regular file"):
        ModelProfileResolver._safe_path(cache_root, candidate.name)


# Every case of the three-part path policy, against the one implementation the resolver, asset
# admission, and the acquisition script share. The per-caller tests above and in
# `test_asset_admission.py` prove each caller reaches this rule and translates its failure; these
# prove the rule itself, so a change to it can be covered from a single site.
@pytest.mark.security
@pytest.mark.parametrize(
    "kind",
    ["regular_file", "contained_symlink", "escaping_symlink", "directory", "fifo", "missing"],
)
def test_contained_regular_file_policy_covers_every_case(tmp_path: Path, kind: str) -> None:
    root = tmp_path / "root"
    root.mkdir()
    target = root / "target.bin"
    target.write_bytes(b"payload")
    candidate = root / "candidate"
    if kind == "regular_file":
        candidate = target
    elif kind == "contained_symlink":
        candidate.symlink_to(target)
    elif kind == "escaping_symlink":
        outside = tmp_path / "outside.bin"
        outside.write_bytes(b"payload")
        candidate.symlink_to(outside)
    elif kind == "directory":
        candidate.mkdir()
    elif kind == "fifo":
        os.mkfifo(candidate)

    if kind in {"regular_file", "contained_symlink"}:
        # A contained link to a regular file is legitimate and resolves to its target.
        assert paths.contained_regular_file(root, candidate.name, kind="model") == target
        return
    expected = FileNotFoundError if kind == "missing" else ValueError
    with pytest.raises(expected):
        paths.contained_regular_file(root, candidate.name, kind="model")


#: The committed detection profile, which carries **no** model-proc: its network declares its own
#: post-processing. Used wherever a claim is about the `object_detection` role.
DETECTION_PROFILE = "coco-detection-v1"
#: The committed profile that does vendor a model-proc beside its document. Used wherever a claim is
#: about the model-proc half of the contract, which the detection profile cannot exercise at all.
MODEL_PROC_PROFILE = "text-detection-v1"
MODEL_PROC_PATH = "model-proc/horizontal-text-detection-0001.json"


def _document(**overrides: object) -> dict[str, Any]:
    """A minimal valid profile document, as JSON rather than as constructed models.

    A document is committed JSON, so validating from a mapping is what the runtime actually does;
    building the models directly would skip the discriminator the `input` field exists for.
    """
    document: dict[str, Any] = {
        "profile_id": "example-detection-v1",
        "profile_version": 1,
        "role": "object_detection",
        "model_family": "example-detector",
        "precision": "FP32",
        "source": {
            "provider": "Example",
            "revision": "1",
            "license": "Apache-2.0",
            "license_url": "https://example.invalid/LICENSE",
            "model_card_url": "https://example.invalid/card",
        },
        "files": [
            {
                "role": "network",
                "path": "example/model.xml",
                "size_bytes": 3,
                "sha256": "1" * 64,
            },
            {
                "role": "weights",
                "path": "example/model.bin",
                "size_bytes": 4,
                "sha256": "2" * 64,
            },
        ],
        "input": {
            "kind": "static",
            "width": 640,
            "height": 640,
            "layout": "NCHW",
            "color_order": "BGR",
        },
        "fingerprint": {"digest": "3" * 64, "model_type": None, "labels": ["cat"]},
        "inference": {
            "device": "CPU",
            "preprocessing_backend": "auto",
            "batch_size": 1,
            "inference_interval": 1,
            "threshold": 0.5,
        },
        "compatibility": {
            "image": "pinned-image",
            "gstreamer": "1.28.2",
            "dl_streamer": "2026.2.0",
        },
        "pin": "toolchain",
    }
    document.update(overrides)
    return document


_DYNAMIC_INPUT = {"kind": "dynamic", "layout": "NCHW", "color_order": "RGB"}


def test_a_dynamic_input_shape_together_with_a_model_proc_is_refused() -> None:
    # Measured in the pinned image: `gvadetect` fails at element construction with "Model width
    # dimension shall be static" when a model-proc declares a resize over a dynamic-width network.
    # An input shape the element cannot accept is a profile rejection at this boundary rather than a
    # pipeline that fails to start, so the illegal pair must not validate.
    with pytest.raises(ValidationError, match="model-proc"):
        ModelProfile.model_validate(
            _document(
                input=_DYNAMIC_INPUT,
                model_proc={"path": MODEL_PROC_PATH, "sha256": "4" * 64},
            )
        )


def test_a_dynamic_input_shape_is_accepted_when_no_model_proc_declares_a_resize() -> None:
    # The other measured cell: a dynamic-shape network with no model-proc loads and detects, so an
    # export that carries its post-processing in `rt_info` needs no reshape stage.
    profile = ModelProfile.model_validate(_document(input=_DYNAMIC_INPUT))

    assert profile.input.kind == "dynamic"
    assert profile.model_proc is None


def test_a_static_input_shape_keeps_its_model_proc() -> None:
    profile = ModelProfile.model_validate(_document(model_proc={"path": MODEL_PROC_PATH, "sha256": "4" * 64}))

    assert profile.input.kind == "static"
    assert profile.input.width == 640
    assert profile.model_proc is not None


#: One derived metadata sidecar, as a document records it: cache-relative like the network and the
#: weights, because the inference element looks for it beside the network file.
_METADATA_SIDECAR = {
    "role": "metadata",
    "path": "example/metadata.yaml",
    "size_bytes": 9,
    "sha256": "5" * 64,
}


def test_a_metadata_sidecar_joins_the_network_and_its_weights() -> None:
    """A third role, because some networks need a companion file the element reads itself.

    Measured in the pinned image: an Ultralytics export declares `model_type=YOLO`, which is not a
    converter name, and DL Streamer translates it only by reading `metadata.yaml` from the network's
    own directory. Without that file `gvadetect` refuses to preroll — "post-processing is NULL" — and
    reports zero detections, so the sidecar is part of what the profile supplies rather than an
    optional extra.
    """
    profile = ModelProfile.model_validate(
        _document(
            input=_DYNAMIC_INPUT,
            files=[*_document()["files"], _METADATA_SIDECAR],  # type: ignore[misc]
        )
    )

    assert [file_spec.role for file_spec in profile.files] == [
        "network",
        "weights",
        "metadata",
    ]


def test_a_profile_recording_an_unknown_file_role_is_refused() -> None:
    # The role set is closed on purpose: a role the runtime does not know would be a file nothing
    # resolves, nothing verifies, and nothing publishes — silently.
    with pytest.raises(ValidationError):
        ModelProfile.model_validate(
            _document(files=[*_document()["files"], _METADATA_SIDECAR | {"role": "labels"}])  # type: ignore[misc]
        )


def test_a_sidecar_recorded_outside_the_networks_own_directory_is_refused() -> None:
    """The sibling relation is unexpressible as a path, so the document has to be held to it.

    DL Streamer derives the sidecar's path by replacing the network file's *name*, so nothing is ever
    handed a path to check. Measured consequence of a document that records it elsewhere: it
    validates, verifies, discovers and hashes, and then `gvadetect` reports "post-processing is NULL",
    refuses to preroll, and the tool answers `MEDIA_CORRUPT` — a model-supply defect diagnosed as
    corrupt media, from a profile that passed every check.
    """
    with pytest.raises(ValidationError, match="one cache directory"):
        ModelProfile.model_validate(
            _document(
                input=_DYNAMIC_INPUT,
                files=[
                    *_document()["files"],  # type: ignore[misc]
                    _METADATA_SIDECAR | {"path": "somewhere-else/metadata.yaml"},
                ],
            )
        )


def test_weights_that_do_not_share_the_networks_stem_are_refused() -> None:
    # OpenVINO finds the weights by replacing the network's suffix, which is why nothing resolves a
    # weights path at all. A document recording a different stem records a file the runtime verifies
    # and the loader never reads, while the bytes it does read are unverified.
    files = _document()["files"]
    assert isinstance(files, list)
    with pytest.raises(ValidationError, match="stem"):
        ModelProfile.model_validate(_document(files=[files[0], files[1] | {"path": "example/other.bin"}]))


@pytest.mark.parametrize("field", ["batch_size", "inference_interval"])
def test_a_batch_setting_the_runtime_would_ignore_is_refused(field: str) -> None:
    # Both are real `gvadetect` properties that nothing here passes to the element and nothing
    # reports, so a document recording anything but 1 would read as a decision the runtime honours.
    # Widening either means wiring it up and asserting it in the lineage, in the same change.
    inference = dict(_document()["inference"])
    with pytest.raises(ValidationError):
        ModelProfile.model_validate(_document(inference=inference | {field: 4}))


@pytest.mark.parametrize(
    ("role", "threshold"),
    [
        # Run by `gvainference` and `gvaclassify`, which have no `threshold` property at all.
        ("person_reidentification", 0.5),
        ("text_recognition", 0.5),
        # Run by `gvadetect`, which filters by it, so leaving it out is a decision nobody made.
        ("object_detection", None),
        ("pose_estimation", None),
    ],
)
def test_a_threshold_is_recorded_exactly_where_the_inference_element_reads_one(
    role: str, threshold: float | None
) -> None:
    """Measured with `gst-inspect-1.0` in the pinned image: only `gvadetect` has a `threshold`.

    A re-ID or recognition document recording one would read as a filtering decision the runtime
    honours, which is the defect the batch settings above are constrained against.
    """
    inference = dict(_document()["inference"])
    with pytest.raises(ValidationError, match="threshold"):
        ModelProfile.model_validate(_document(role=role, inference=inference | {"threshold": threshold}))


@pytest.mark.parametrize("role", ["object_detection", "text_detection", "pose_estimation", "person_reidentification"])
def test_a_precision_hint_is_refused_for_a_role_whose_adapter_does_not_apply_one(role: str) -> None:
    """A hint nothing passes to the element would compile in bf16 under a document saying f32.

    Only the recogniser's adapter applies one today. The detection, event and tracking adapters gain
    it in a later change, which widens this set in the same commit.
    """
    inference = dict(_document()["inference"])
    if role == "person_reidentification":
        inference["threshold"] = None

    with pytest.raises(ValidationError, match="precision_hint"):
        ModelProfile.model_validate(_document(role=role, inference=inference | {"precision_hint": "f32"}))


@pytest.mark.parametrize("hint", ["f32", "bf16"])
def test_a_profile_may_pin_the_runtime_inference_precision(hint: str) -> None:
    """Measured in the pinned image on this Xeon: the CPU plugin runs bf16 unless told otherwise.

    For the PP-OCRv5 digits head that default decides the result (end-to-end C .749 in bf16 against
    .916 in f32), so the precision the runtime computes in is a behaviour-controlling value the
    profile has to be able to record.
    """
    inference = dict(_document()["inference"])

    profile = ModelProfile.model_validate(
        _document(
            role="text_recognition",
            inference=inference | {"precision_hint": hint, "threshold": None},
        )
    )

    assert profile.inference.precision_hint == hint


@pytest.mark.parametrize("hint", ["FP32", "fp32", "f16", "u8", ""])
def test_an_inference_precision_outside_the_closed_set_is_refused(hint: str) -> None:
    # `FP32` is the IR precision's spelling, not OpenVINO's hint value: accepting it would hand the
    # element a key it refuses only when the first request compiles the model.
    inference = dict(_document()["inference"])

    with pytest.raises(ValidationError, match="precision_hint"):
        ModelProfile.model_validate(_document(inference=inference | {"precision_hint": hint}))


def test_a_profile_recording_no_inference_precision_keeps_the_plugin_default() -> None:
    assert ModelProfile.model_validate(_document()).inference.precision_hint is None


def test_only_the_digits_profile_pins_an_inference_precision() -> None:
    """Every other committed profile still runs at the plugin default, as before the field existed.

    Pinning one is a measured decision per profile (bf16 against f32 on its own labelled media), not
    a side effect of the field arriving. The digits head pins f32 because a measurement showed bf16 losing it
    a sixth of its labels end to end. When another profile pins one, this list moves with it.
    """
    pinned = {
        profile.profile_id: profile.inference.precision_hint
        for profile in (
            ModelProfile.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted(profiles_directory().glob("*.json"))
        )
        if profile.inference.precision_hint is not None
    }

    assert pinned == {"text-recognition-digits-v1": "f32"}


def test_a_profile_recording_a_sidecar_but_no_weights_is_refused() -> None:
    # The sidecar is additional, never a substitute: a network and its weights are still required.
    files = _document()["files"]
    assert isinstance(files, list)
    with pytest.raises(ValidationError, match="network"):
        ModelProfile.model_validate(_document(files=[files[0], _METADATA_SIDECAR]))


_CACHED_FILE_NAMES = {
    "network": "model.xml",
    "weights": "model.bin",
    "metadata": "metadata.yaml",
}


def _cached_document(cache_root: Path, contents: dict[str, bytes]) -> dict[str, Any]:
    """A document recording exactly `contents`, with those bytes written into the cache."""
    files = []
    for role, payload in contents.items():
        relative = f"example/{_CACHED_FILE_NAMES[role]}"
        path = cache_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        files.append(
            {
                "role": role,
                "path": relative,
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    return _document(input=_DYNAMIC_INPUT, files=files)


@pytest.mark.security
@pytest.mark.anyio
async def test_resolution_verifies_a_metadata_sidecar_no_caller_is_handed_the_path_of(
    tmp_path: Path,
) -> None:
    """The sidecar is hashed per call like every other recorded file, and it has to be.

    Nothing receives its path: DL Streamer finds it itself, beside the network. A file nothing
    resolves is a file nothing would otherwise hash — and this one decides which converter runs, so
    content that moved under a matching size would change what the detector reports rather than
    fail. The tamper below keeps the recorded length for exactly that reason.
    """
    cache_root = tmp_path / "cache"
    document = tmp_path / "example-detection-v1.json"
    document.write_text(
        json.dumps(
            _cached_document(
                cache_root,
                {
                    "network": b"<net/>",
                    "weights": b"weights",
                    "metadata": b"task: detect\n",
                },
            )
        ),
        encoding="utf-8",
    )
    resolver = ModelProfileResolver(manifest_path=document, cache_root=cache_root)

    resolved = await resolver.resolve("example-detection-v1", profile_version=1)

    assert resolved.network_path == cache_root / "example" / "model.xml"
    sidecar = cache_root / "example" / "metadata.yaml"
    sidecar.write_bytes(b"task: segmen\n")
    assert sidecar.stat().st_size == 13
    with pytest.raises(ModelProfileError):
        await resolver.resolve("example-detection-v1", profile_version=1)


def _install(cache_root: Path, profile: ModelProfile, *, size_bytes: int | None = None) -> None:
    """Create cache bytes of the recorded size, without the recorded content.

    Presence is what discovery checks, so a sparse file of the right length is exactly the state a
    cheap startup check must accept and a per-call hash must still reject.
    """
    for file_spec in profile.files:
        path = cache_root / file_spec.path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            handle.truncate(file_spec.size_bytes if size_bytes is None else size_bytes)


def _committed(profile_id: str) -> ModelProfile:
    return ModelProfile.model_validate_json((profiles_directory() / f"{profile_id}.json").read_text(encoding="utf-8"))


@pytest.mark.anyio
async def test_resolution_succeeds_when_the_cache_root_is_not_the_documents_grandparent(
    tmp_path: Path,
) -> None:
    # The break a cache-root resolution rule would have shipped: the model-proc is package data, so
    # it resolves against the profiles package wherever the document and the cache happen to sit.
    profile = _committed(MODEL_PROC_PROFILE)
    cache_root = tmp_path / "somewhere" / "cache"
    cache_root.mkdir(parents=True)
    for file_spec in profile.files:
        path = cache_root / file_spec.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    document = tmp_path / "elsewhere" / f"{MODEL_PROC_PROFILE}.json"
    document.parent.mkdir(parents=True)
    relaxed = profile.model_dump(mode="json")
    for file_spec in relaxed["files"]:
        file_spec["size_bytes"] = 0
        file_spec["sha256"] = hashlib.sha256(b"").hexdigest()
    document.write_text(json.dumps(relaxed), encoding="utf-8")

    resolved = await ModelProfileResolver(manifest_path=document, cache_root=cache_root).resolve(
        MODEL_PROC_PROFILE, profile_version=1
    )

    assert resolved.model_proc_path == profiles_directory() / MODEL_PROC_PATH
    assert profile.model_proc is not None
    assert resolved.model_proc_sha256 == profile.model_proc.sha256
    assert resolved.network_path.parent == cache_root / Path(profile.files[0].path).parent


@pytest.mark.security
@pytest.mark.anyio
async def test_a_model_proc_whose_recorded_hash_moved_is_an_unavailable_profile(
    tmp_path: Path,
) -> None:
    profile = _committed(MODEL_PROC_PROFILE)
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    for file_spec in profile.files:
        path = cache_root / file_spec.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    document = tmp_path / f"{MODEL_PROC_PROFILE}.json"
    tampered = profile.model_dump(mode="json")
    for file_spec in tampered["files"]:
        file_spec["size_bytes"] = 0
        file_spec["sha256"] = hashlib.sha256(b"").hexdigest()
    tampered["model_proc"]["sha256"] = "0" * 64
    document.write_text(json.dumps(tampered), encoding="utf-8")

    with pytest.raises(ModelProfileError):
        await ModelProfileResolver(manifest_path=document, cache_root=cache_root).resolve(
            MODEL_PROC_PROFILE, profile_version=1
        )


def test_every_committed_profile_document_validates_and_its_references_resolve() -> None:
    # The manifest's own location decides where its relative references resolve, so this is a
    # test rather than an inspection. It also pins the recorded
    # model-proc hash to the vendored bytes: a moved file without a moved hash is drift.
    documents = sorted(profiles_directory().glob("*.json"))

    assert [path.stem for path in documents] == [
        "coco-detection-v1",
        "person-pose-v1",
        "person-reid-v1",
        "text-detection-v1",
        "text-recognition-digits-v1",
        "text-recognition-v1",
    ]
    for path in documents:
        profile = ModelProfile.model_validate_json(path.read_text(encoding="utf-8"))
        assert profile.profile_id == path.stem
        if profile.model_proc is None:
            continue
        vendored = paths.contained_regular_file(profiles_directory(), profile.model_proc.path, kind="model")
        assert hashlib.sha256(vendored.read_bytes()).hexdigest() == profile.model_proc.sha256


def test_committed_profile_documents_live_only_in_the_package() -> None:
    # Profile documents are package data, so the runtime always knows where they are — in a wheel
    # install as much as in the image. A second copy under `models/` would be a competing authority.
    assert sorted((REPOSITORY_ROOT / "models").glob("*.json")) == []


def test_discovery_reports_a_profile_with_no_cached_bytes_as_not_installed(
    tmp_path: Path,
) -> None:
    cache_root = tmp_path / "cache"
    cache_root.mkdir()

    installed = InstalledProfiles.discover(cache_root)

    assert installed.for_role("object_detection") == []
    assert installed.resolvers_for_role("object_detection") == {}


@pytest.mark.anyio
async def test_discovery_admits_present_bytes_without_hashing_them(tmp_path: Path) -> None:
    # Startup checks presence — path policy plus size — so a large model costs a stat. Full hash
    # verification stays per call, which this proves by resolving the same profile and watching it
    # fail on content that discovery accepted.
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    _install(cache_root, _committed(DETECTION_PROFILE))

    installed = InstalledProfiles.discover(cache_root)

    assert [profile.profile_id for profile in installed.for_role("object_detection")] == [DETECTION_PROFILE]
    assert installed.for_role("text_detection") == []
    resolvers = installed.resolvers_for_role("object_detection")
    assert list(resolvers) == [(DETECTION_PROFILE, 1)]
    with pytest.raises(ModelProfileError):
        await resolvers[(DETECTION_PROFILE, 1)].resolve(DETECTION_PROFILE, profile_version=1)


@pytest.mark.security
def test_discovery_refuses_a_cached_file_whose_size_disagrees_with_the_document(
    tmp_path: Path,
) -> None:
    # Bytes absent is normal; bytes present and wrong is an operator error worth naming at startup
    # rather than a tool that silently disappears.
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    _install(cache_root, _committed(DETECTION_PROFILE), size_bytes=1)

    with pytest.raises(ModelProfileError, match=DETECTION_PROFILE):
        InstalledProfiles.discover(cache_root)


# Operator profiles: documents an operator keeps in their own directory, outside the package, whose
# identifier is derived from the document's own content so one identifier can only ever mean one set of
# bytes. The digest is recomputed here from the documented rule rather than through production code, so
# a change to the canonicalization fails these tests instead of moving with them.


def _operator_digest(document: dict[str, Any]) -> str:
    content = {key: value for key, value in document.items() if key != "profile_id"}
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _operator_content(
    cache_root: Path,
    operator_root: Path | None = None,
    *,
    model_proc: bytes | None = None,
    **overrides: object,
) -> dict[str, Any]:
    """An operator document's content, with its bytes written into the cache and the operator root."""
    files = []
    for role, payload in (("network", b"<net/>"), ("weights", b"weights")):
        relative = f"operator-models/{_CACHED_FILE_NAMES[role]}"
        path = cache_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        files.append(
            {
                "role": role,
                "path": relative,
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    # The runtime the committed catalog is pinned to, which an operator document must name too.
    content = _document(
        files=files,
        pin="operator_supplied",
        compatibility=_committed(DETECTION_PROFILE).compatibility.model_dump(mode="json"),
    )
    del content["profile_id"]
    if model_proc is not None:
        assert operator_root is not None
        digest = hashlib.sha256(model_proc).hexdigest()
        stored = operator_root / "model-proc" / f"{digest}.json"
        stored.parent.mkdir(parents=True, exist_ok=True)
        stored.write_bytes(model_proc)
        content["model_proc"] = {"path": f"model-proc/{digest}.json", "sha256": digest}
    content.update(overrides)
    return content


def _write_operator_document(
    operator_root: Path,
    content: dict[str, Any],
    *,
    name: str = "tiny",
    profile_id: str | None = None,
    file_name: str | None = None,
) -> tuple[str, Path]:
    """Write `content` under its derived identifier, or under the one a test supplies to break it."""
    derived = f"operator.{name}-{_operator_digest(content)[:16]}"
    profile_id = derived if profile_id is None else profile_id
    operator_root.mkdir(parents=True, exist_ok=True)
    document = operator_root / (file_name or f"{profile_id}.json")
    document.write_text(json.dumps({"profile_id": profile_id, **content}), encoding="utf-8")
    return derived, document


def _roots(tmp_path: Path) -> tuple[Path, Path]:
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    operator_root = tmp_path / "operator"
    operator_root.mkdir()
    return cache_root, operator_root


@pytest.mark.anyio
async def test_an_operator_profile_is_installed_beside_the_committed_ones(tmp_path: Path) -> None:
    cache_root, operator_root = _roots(tmp_path)
    _install(cache_root, _committed(DETECTION_PROFILE))
    profile_id, _ = _write_operator_document(operator_root, _operator_content(cache_root))

    installed = InstalledProfiles.discover(cache_root, operator_root=operator_root)

    assert [profile.profile_id for profile in installed.for_role("object_detection")] == [
        DETECTION_PROFILE,
        profile_id,
    ]
    resolvers = installed.resolvers_for_role("object_detection")
    resolved = await resolvers[(profile_id, 1)].resolve(profile_id, profile_version=1)
    assert resolved.manifest.pin == "operator_supplied"
    assert resolved.network_path == cache_root / "operator-models" / "model.xml"
    assert resolved.network_sha256 == hashlib.sha256(b"<net/>").hexdigest()
    assert resolved.model_proc_path is None
    # Sixty-four bits of content digest: short enough to type, long enough that a changed document
    # always changes the identifier.
    assert len(profile_id.rsplit("-", 1)[1]) == 16


@pytest.mark.security
def test_an_edited_operator_document_is_refused_naming_the_id_its_content_digests_to(
    tmp_path: Path,
) -> None:
    """Same identifier, different bytes, is the substitution the derived identifier exists to stop."""
    cache_root, operator_root = _roots(tmp_path)
    content = _operator_content(cache_root)
    original, _ = _write_operator_document(operator_root, content)
    edited = {**content, "inference": {**content["inference"], "threshold": 0.25}}
    _write_operator_document(operator_root, edited, profile_id=original)
    expected = f"operator.tiny-{_operator_digest(edited)[:16]}"

    with pytest.raises(ModelProfileError, match=expected):
        InstalledProfiles.discover(cache_root, operator_root=operator_root)


@pytest.mark.security
def test_a_renamed_operator_document_is_refused_naming_the_id_its_content_digests_to(
    tmp_path: Path,
) -> None:
    cache_root, operator_root = _roots(tmp_path)
    derived, document = _write_operator_document(operator_root, _operator_content(cache_root))
    document.rename(operator_root / "operator.tiny-0000000000000000.json")

    with pytest.raises(ModelProfileError, match=derived):
        InstalledProfiles.discover(cache_root, operator_root=operator_root)


@pytest.mark.parametrize(
    "profile_id",
    [
        "tiny-detector-v1",
        DETECTION_PROFILE,
        "operator.Tiny-0123456789abcdef",
        "operator.tiny",
        # Twelve hex digits, which was the digest length before it was widened to sixteen.
        "operator.tiny-123456789abc",
    ],
)
def test_an_operator_document_without_a_derived_operator_identifier_is_refused(tmp_path: Path, profile_id: str) -> None:
    """No prefix, a committed identifier, or a malformed one: none can be an operator profile."""
    cache_root, operator_root = _roots(tmp_path)
    _write_operator_document(operator_root, _operator_content(cache_root), profile_id=profile_id)

    with pytest.raises(ModelProfileError, match="operator identifier"):
        InstalledProfiles.discover(cache_root, operator_root=operator_root)


@pytest.mark.security
@pytest.mark.parametrize("pin", ["content_hash", "upstream_revision", "toolchain"])
def test_an_operator_document_claiming_a_committed_pin_is_refused(tmp_path: Path, pin: str) -> None:
    """Nobody upstream corroborates an operator's hashes, so the document may not say otherwise."""
    cache_root, operator_root = _roots(tmp_path)
    content = _operator_content(cache_root, pin=pin)
    if pin == "content_hash":
        for file_spec in content["files"]:
            file_spec["url"] = "https://example.invalid/model"
    _write_operator_document(operator_root, content)

    with pytest.raises(ModelProfileError, match="operator_supplied"):
        InstalledProfiles.discover(cache_root, operator_root=operator_root)


def test_a_speech_document_in_the_operator_root_is_refused(tmp_path: Path) -> None:
    """Operator documents are image model profiles only; a local speech model is not swappable yet."""
    cache_root, operator_root = _roots(tmp_path)
    _write_operator_document(operator_root, _operator_content(cache_root, role="speech_recognition"))

    with pytest.raises(ModelProfileError, match="not a valid image model profile"):
        InstalledProfiles.discover(cache_root, operator_root=operator_root)


def test_an_operator_detector_naming_no_label_and_no_model_proc_is_refused(tmp_path: Path) -> None:
    """Checked from the document alone, so a hand-written document gets it as a generated one does."""
    cache_root, operator_root = _roots(tmp_path)
    content = _operator_content(cache_root)
    content["fingerprint"] = {**content["fingerprint"], "labels": []}
    _write_operator_document(operator_root, content)

    with pytest.raises(ModelProfileError, match="neither fingerprint labels nor a model-proc"):
        InstalledProfiles.discover(cache_root, operator_root=operator_root)


def test_an_unreadable_operator_root_stops_discovery_rather_than_installing_nothing(
    tmp_path: Path,
) -> None:
    """A root the server cannot list must not read as a root with no documents in it."""
    cache_root, operator_root = _roots(tmp_path)
    _write_operator_document(operator_root, _operator_content(cache_root))
    operator_root.chmod(0o311)
    try:
        with pytest.raises(ModelProfileError, match=str(operator_root)):
            InstalledProfiles.discover(cache_root, operator_root=operator_root)
    finally:
        operator_root.chmod(0o755)


def test_an_operator_document_naming_another_runtime_is_refused(tmp_path: Path) -> None:
    """Its compatibility reaches every result's lineage, so it must name the runtime that runs it."""
    cache_root, operator_root = _roots(tmp_path)
    content = _operator_content(cache_root)
    content["compatibility"] = {**content["compatibility"], "dl_streamer": "2025.0.0"}
    _write_operator_document(operator_root, content)

    with pytest.raises(ModelProfileError, match="make describe-model"):
        InstalledProfiles.discover(cache_root, operator_root=operator_root)


def test_a_hand_written_ultralytics_document_without_its_sidecar_is_refused(
    tmp_path: Path,
) -> None:
    """Without `metadata.yaml` the element prerolls nothing and every call reports no detections."""
    cache_root, operator_root = _roots(tmp_path)
    content = _operator_content(cache_root)
    content["fingerprint"] = {**content["fingerprint"], "model_type": "YOLO"}
    _write_operator_document(operator_root, content)

    with pytest.raises(ModelProfileError, match="metadata.yaml"):
        InstalledProfiles.discover(cache_root, operator_root=operator_root)


def test_an_operator_sidecar_under_another_name_is_refused(tmp_path: Path) -> None:
    """The element reads `metadata.yaml` beside the network, whatever the document calls its file."""
    cache_root, operator_root = _roots(tmp_path)
    content = _operator_content(cache_root)
    sidecar = cache_root / "operator-models" / "sidecar.yaml"
    sidecar.write_bytes(b"task: detect\n")
    content["files"].append(
        {
            "role": "metadata",
            "path": "operator-models/sidecar.yaml",
            "size_bytes": sidecar.stat().st_size,
            "sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest(),
        }
    )
    content["fingerprint"] = {**content["fingerprint"], "model_type": "YOLO"}
    _write_operator_document(operator_root, content)

    with pytest.raises(ModelProfileError, match="metadata.yaml"):
        InstalledProfiles.discover(cache_root, operator_root=operator_root)


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), 5.0, -0.1])
def test_an_operator_threshold_outside_zero_to_one_is_refused(tmp_path: Path, threshold: float) -> None:
    cache_root, operator_root = _roots(tmp_path)
    content = _operator_content(cache_root)
    content["inference"] = {**content["inference"], "threshold": threshold}
    _write_operator_document(operator_root, content)

    with pytest.raises(ModelProfileError, match="threshold"):
        InstalledProfiles.discover(cache_root, operator_root=operator_root)


@pytest.mark.parametrize("claim", [{"pin": "operator_supplied"}, {"profile_id": "operator.tiny-0123456789abcdef"}])
def test_a_committed_document_claiming_the_operator_tier_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, claim: dict[str, str]
) -> None:
    package = tmp_path / "package"
    package.mkdir()
    document = {**_document(), **claim}
    (package / f"{document['profile_id']}.json").write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(models, "profiles_directory", lambda: package)

    with pytest.raises(ModelProfileError, match="operator tier"):
        InstalledProfiles.discover(tmp_path)


def test_no_committed_profile_claims_the_operator_tier() -> None:
    for document in sorted(profiles_directory().glob("*.json")):
        profile = ModelProfile.model_validate_json(document.read_text(encoding="utf-8"))
        assert not profile.profile_id.startswith("operator.")
        assert profile.pin != "operator_supplied"


@pytest.mark.anyio
async def test_an_operator_document_edited_after_discovery_does_not_change_what_resolves(
    tmp_path: Path,
) -> None:
    """The document is captured at startup, so the identifier keeps meaning what was checked."""
    cache_root, operator_root = _roots(tmp_path)
    content = _operator_content(cache_root)
    profile_id, document = _write_operator_document(operator_root, content)
    installed = InstalledProfiles.discover(cache_root, operator_root=operator_root)
    edited = {**content, "inference": {**content["inference"], "threshold": 0.25}}
    document.write_text(json.dumps({"profile_id": profile_id, **edited}), encoding="utf-8")

    resolver = installed.resolvers_for_role("object_detection")[(profile_id, 1)]
    resolved = await resolver.resolve(profile_id, profile_version=1)
    document.unlink()
    again = await resolver.resolve(profile_id, profile_version=1)

    assert resolved.manifest.inference.threshold == 0.5
    assert again.manifest == resolved.manifest


@pytest.mark.anyio
async def test_an_operator_model_proc_resolves_under_the_operator_root(tmp_path: Path) -> None:
    cache_root, operator_root = _roots(tmp_path)
    payload = b'{"json_schema_version": "2.2.0"}'
    content = _operator_content(cache_root, operator_root, model_proc=payload)
    profile_id, _ = _write_operator_document(operator_root, content)
    digest = hashlib.sha256(payload).hexdigest()

    installed = InstalledProfiles.discover(cache_root, operator_root=operator_root)
    resolver = installed.resolvers_for_role("object_detection")[(profile_id, 1)]
    resolved = await resolver.resolve(profile_id, profile_version=1)

    assert resolved.model_proc_path == operator_root / "model-proc" / f"{digest}.json"
    assert resolved.model_proc_sha256 == digest
    # Hashed per call, like every other recorded file.
    assert resolved.model_proc_path is not None
    resolved.model_proc_path.write_bytes(payload.replace(b"2.2.0", b"2.2.1"))
    with pytest.raises(ModelProfileError):
        await resolver.resolve(profile_id, profile_version=1)


@pytest.mark.security
def test_an_operator_model_proc_not_stored_by_its_own_digest_is_refused(tmp_path: Path) -> None:
    cache_root, operator_root = _roots(tmp_path)
    content = _operator_content(cache_root, operator_root, model_proc=b"{}")
    content["model_proc"] = {**content["model_proc"], "path": "model-proc/detector.json"}
    _write_operator_document(operator_root, content)

    with pytest.raises(ModelProfileError, match="model-proc"):
        InstalledProfiles.discover(cache_root, operator_root=operator_root)


@pytest.mark.security
def test_an_operator_document_symlinked_out_of_the_root_is_refused(tmp_path: Path) -> None:
    cache_root, operator_root = _roots(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    _, outside = _write_operator_document(elsewhere, _operator_content(cache_root))
    (operator_root / outside.name).symlink_to(outside)

    with pytest.raises(ModelProfileError, match=outside.name):
        InstalledProfiles.discover(cache_root, operator_root=operator_root)


@pytest.mark.parametrize("damage", ["absent", "partial", "wrong_size"])
def test_missing_operator_bytes_stop_discovery_naming_the_document_and_the_paths(tmp_path: Path, damage: str) -> None:
    """Unlike a committed profile, absent bytes are an error: the operator wrote this document to serve it.

    The message names the document and each path, and never `prepare-models`, which cannot supply
    an operator's bytes.
    """
    cache_root, operator_root = _roots(tmp_path)
    _, document = _write_operator_document(operator_root, _operator_content(cache_root))
    network = cache_root / "operator-models" / "model.xml"
    weights = cache_root / "operator-models" / "model.bin"
    if damage == "absent":
        network.unlink()
        weights.unlink()
    elif damage == "partial":
        weights.unlink()
    else:
        weights.write_bytes(b"weight")

    with pytest.raises(ModelProfileError) as refused:
        InstalledProfiles.discover(cache_root, operator_root=operator_root)

    message = str(refused.value)
    assert str(document) in message
    assert str(weights) in message
    assert (str(network) in message) is (damage == "absent")
    assert "prepare-models" not in message


def test_an_unrecorded_sidecar_beside_an_operator_network_stops_discovery(tmp_path: Path) -> None:
    """DL Streamer reads `metadata.yaml` beside the network by name, whatever the document records.

    So a sidecar the document does not record is bytes that choose post-processing while the
    identifier does not pin them and no call hashes them. Refused for every `model_type`, because
    which values make the element read it is not proved; `describe-model` records the file whenever
    it is present, so only a hand-written document can reach this.
    """
    cache_root, operator_root = _roots(tmp_path)
    _, document = _write_operator_document(operator_root, _operator_content(cache_root))
    sidecar = cache_root / "operator-models" / "metadata.yaml"
    sidecar.write_text("task: detect\n", encoding="utf-8")

    with pytest.raises(ModelProfileError) as refused:
        InstalledProfiles.discover(cache_root, operator_root=operator_root)

    message = str(refused.value)
    assert str(document) in message
    assert str(sidecar) in message


def test_the_fingerprint_digest_ignores_key_order_and_moves_with_a_changed_value() -> None:
    # The durable pin: it must not move when a mapping is built in a different order, and it must
    # move when the network's declared post-processing does.
    port = ModelPortDescription(name="images", partial_shape="[1,3,640,640]", element_type="f32")
    ordered = ModelDescription(model_info={"labels": "cat dog", "model_type": "YOLO"}, inputs=[port], outputs=[port])
    reordered = ModelDescription(model_info={"model_type": "YOLO", "labels": "cat dog"}, inputs=[port], outputs=[port])
    changed = ModelDescription(
        model_info={"labels": "cat dog", "model_type": "yolo_v11"}, inputs=[port], outputs=[port]
    )

    assert model_fingerprint_digest(ordered) == model_fingerprint_digest(reordered)
    assert model_fingerprint_digest(changed) != model_fingerprint_digest(ordered)
    assert len(model_fingerprint_digest(ordered)) == 64


#: One hand-built description and the digest it must produce, forever. Every other assertion about the
#: fingerprint is relational — `f(x) == f(x)`, `f(a) != f(b)`, sixty-four characters — and all of them
#: hold for a digest whose *value* has moved: the canonicalization is a JSON dump of the whole
#: `ModelDescription` field set, so adding one field, renaming one, or changing the separators leaves
#: every relational node green while invalidating every fingerprint already committed. The next
#: `prepare-models` then reports a divergence for a byte-identical export, and the documented
#: resolution — bump `profile_version` — rebrands an unchanged model as a new one, which is exactly the
#: distinction the two-tier pin exists to keep. Recomputing this literal is a decision about every
#: committed document, so it belongs in the same change as the field it adds.
CANONICAL_DESCRIPTION = {
    "model_info": {"labels": "cat dog", "model_type": "YOLO"},
    "inputs": [{"name": "images", "partial_shape": "[1,3,640,640]", "element_type": "f32"}],
    "outputs": [{"name": "output:0", "partial_shape": "[1,84,8400]", "element_type": "f32"}],
}
CANONICAL_DIGEST = "584bfc1b367fc23cc1a4919a9d6cd9cc64170abc82f0302b1e05fbf5657cd670"


def test_the_fingerprint_digest_of_one_described_network_is_a_fixed_literal() -> None:
    described = ModelDescription.model_validate(CANONICAL_DESCRIPTION)

    assert model_fingerprint_digest(described) == CANONICAL_DIGEST
    # And the field set is pinned with it, because a digest literal alone cannot say whether a new
    # field was *ignored* or simply never offered: this is the description the literal was taken from.
    # `derivation` is the one field added since, and it is left out of the digest while empty, which
    # is what keeps this literal, and every committed fingerprint, where it was.
    assert set(ModelDescription.model_fields) == {*CANONICAL_DESCRIPTION, "derivation"}
    assert described.fingerprinted() == CANONICAL_DESCRIPTION


@pytest.mark.security
@pytest.mark.parametrize("kind", ["directory", "fifo"])
def test_prepare_models_destination_rejects_non_regular_file(tmp_path: Path, kind: str) -> None:
    # The acquisition script applies the same three-part path policy as the resolver, so a
    # directory or a special file already occupying an approved destination is rejected rather
    # than treated as a missing download target.
    output_root = tmp_path / "cache"
    (output_root / "profile").mkdir(parents=True)
    candidate = output_root / "profile" / kind
    if kind == "directory":
        candidate.mkdir()
    else:
        os.mkfifo(candidate)

    with pytest.raises(ValueError, match="regular file"):
        direct.safe_destination(output_root, f"profile/{kind}")


def test_prepare_models_destination_allows_an_absent_download_target(
    tmp_path: Path,
) -> None:
    # Acquisition resolves the destination before the bytes exist, so containment must hold
    # for a path that is not there yet.
    output_root = tmp_path / "cache"
    output_root.mkdir()

    destination = direct.safe_destination(output_root, "profile/model.bin")

    assert destination == output_root.resolve() / "profile" / "model.bin"


def test_prepare_models_acquires_files_a_container_user_can_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every directory acquisition creates is readable by the container's unprivileged user.

    Required integration tests mount this cache read-only into the pinned image and run as a user
    owning none of these files, so acquisition may not leave a published mode to the operator's
    umask. A committed profile's files sit **two** directories below the cache root, so the
    destination here is two levels deep and the cache root does not exist at entry: a one-level
    destination under a pre-created root cannot see a mode left unset on anything but the leaf, and
    neither can a container run on a host whose own uid matches the image's. Asset admission holds
    the same invariant; both read the policy from `media_mcp.paths`.
    """
    content = b"model bytes"
    manifest = tmp_path / "profile.json"
    model_proc = tmp_path / "model-proc.json"
    model_proc.write_bytes(b"{}")
    manifest.write_text(
        json.dumps(
            {
                "model_proc": {
                    "path": str(model_proc),
                    "sha256": hashlib.sha256(b"{}").hexdigest(),
                },
                "files": [
                    {
                        "role": "network",
                        "path": "profile/FP32/model.xml",
                        "url": f"https://{next(iter(direct.ALLOWED_HOSTS))}/model.xml",
                        "size_bytes": len(content),
                        "sha256": hashlib.sha256(content).hexdigest(),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(direct, "urlopen", lambda url, timeout: _StubResponse(content, url))
    output_root = tmp_path / "cache"
    restrictive_umask = os.umask(0o077)
    try:
        direct.acquire(output_root, manifest)
    finally:
        os.umask(restrictive_umask)

    acquired = output_root / "profile" / "FP32" / "model.xml"
    assert stat.S_IMODE(acquired.stat().st_mode) == paths.PUBLISHED_FILE_MODE
    for directory in (output_root, output_root / "profile", acquired.parent):
        assert stat.S_IMODE(directory.stat().st_mode) == paths.PUBLISHED_DIRECTORY_MODE, directory


@pytest.mark.security
def test_prepare_models_destination_rejects_escaping_symlink(tmp_path: Path) -> None:
    output_root = tmp_path / "cache"
    output_root.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"model")
    (output_root / "escape.bin").symlink_to(outside)

    with pytest.raises(ValueError):
        direct.safe_destination(output_root, "escape.bin")


@pytest.mark.security
def test_the_direct_allowlist_is_exactly_the_measured_origins() -> None:
    """Widening it is a supply-chain decision, so it has to move this test as well as the code.

    Hugging Face answers a `resolve/<commit>/` request itself with a relative 307 for a small file,
    and with a 302 to its CDN for a large one; both were measured on 2026-10-09. A CDN host for
    another region would be a new decision, not a fix.
    """
    assert direct.ALLOWED_HOSTS == {
        "storage.openvinotoolkit.org",
        "huggingface.co",
        "us.aws.cdn.hf.co",
    }


@pytest.mark.security
def test_a_redirect_to_an_unlisted_host_is_refused_before_it_is_followed() -> None:
    """Every hop is checked, not only the last: an unlisted host is never contacted at all."""
    handler = direct.AllowlistedRedirects()
    request = Request("https://huggingface.co/OpenVINO/model/resolve/0/model.bin")
    headers = HTTPMessage()

    followed = handler.redirect_request(
        request, BytesIO(), 302, "Found", headers, "https://us.aws.cdn.hf.co/xet-bridge-us/object"
    )
    assert followed is not None
    assert followed.full_url == "https://us.aws.cdn.hf.co/xet-bridge-us/object"
    for refused in ("https://cdn.example.invalid/object", "http://us.aws.cdn.hf.co/object"):
        with pytest.raises(RuntimeError, match="unapproved model redirect"):
            handler.redirect_request(request, BytesIO(), 302, "Found", headers, refused)


@pytest.mark.security
def test_a_final_url_on_an_unlisted_host_is_still_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The response's own URL is re-checked too, whatever opener produced it, and nothing is named."""
    content = b"model bytes"
    manifest = tmp_path / "profile.json"
    manifest.write_text(
        json.dumps(
            {
                "files": [
                    {
                        "role": "network",
                        "path": "profile/model.xml",
                        "url": "https://huggingface.co/OpenVINO/model/resolve/0/model.xml",
                        "size_bytes": len(content),
                        "sha256": hashlib.sha256(content).hexdigest(),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        direct,
        "urlopen",
        lambda url, timeout: _StubResponse(content, "https://cdn.example.invalid/model.xml"),
    )
    output_root = tmp_path / "cache"

    with pytest.raises(RuntimeError, match="unapproved model redirect"):
        direct.acquire(output_root, manifest)

    assert not (output_root / "profile" / "model.xml").exists()
    assert not (output_root / "profile" / "model.xml.part").exists()


@pytest.mark.security
def test_acquisition_opens_through_the_allowlisting_redirect_handler_only() -> None:
    """A second, plain redirect handler in the opener would follow a hop this one refused."""
    redirect_handlers = [
        handler for handler in cast(Any, direct._OPENER).handlers if isinstance(handler, HTTPRedirectHandler)
    ]

    assert [type(handler) for handler in redirect_handlers] == [direct.AllowlistedRedirects]


@pytest.mark.security
def test_a_derivation_input_whose_final_url_is_unlisted_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`download_verified` is how `derived_networks` fetches, so it re-checks the final URL as well."""
    content = b"onnx bytes"
    monkeypatch.setattr(
        direct,
        "urlopen",
        lambda url, timeout: _StubResponse(content, "https://cdn.example.invalid/inference.onnx"),
    )
    file_spec = {
        "url": "https://huggingface.co/PaddlePaddle/model/resolve/0/inference.onnx",
        "path": "inputs/inference.onnx",
        "size_bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }

    with pytest.raises(RuntimeError, match="unapproved model redirect"):
        direct.download_verified(tmp_path, file_spec)

    assert not (tmp_path / "inputs" / "inference.onnx").exists()
