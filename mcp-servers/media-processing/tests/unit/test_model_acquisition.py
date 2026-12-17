# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Acquisition, fingerprint, and propose-never-overwrite, for the `acquisition/` package.

The load-bearing claim here is an **ordering** one: a candidate export is compared with the committed
document before anything is published, so the refusal tests pass a publisher that fails if it is ever
called. A test that only asserted "an error was raised" would pass for a package that published the
bytes first and complained afterwards.

Every test that reaches publication uses the real `ExternalAssetImporter`, because reusing that one
publisher — rather than adding a third — is what keeps the published-mode policy and the atomic
rename in exactly one place. `tests/unit/test_model_profile.py` owns the shared path-policy cases and
the direct HTTPS path; this file owns the container-driven phases, the derivation, and the proposal.

Doubles are patched **on the module that calls the collaborator**, never on the one that defines it:
an import binds a name, so patching the definition site leaves the caller holding the original.
"""

# One module for the whole package under test, as the docstring describes; splitting it by phase is a
# separate change.
# pylint: disable=too-many-lines

import fnmatch
import hashlib
import json
import os
import pwd
import re
import stat
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import cast, get_args, get_type_hints

import pytest

from acquisition import candidates as candidate_phase
from acquisition import (
    catalog,
    containers,
    derivations,
    derived_networks,
    descriptions,
    direct,
    identity,
    preparation,
    verification,
)
from acquisition import recipes as recipe_catalog
from acquisition.candidates import model_fingerprint_digest
from acquisition.catalog import pinned_compatibility
from acquisition.descriptions import ModelDescription, ModelPortDescription
from acquisition.direct import ALLOWED_HOSTS
from acquisition.in_image.paddle_dictionary import character_dict
from acquisition.recipes import AcquisitionRecipe, NetworkDerivation
from media_mcp import paths
from media_mcp.pipelines import models as profile_contract
from media_mcp.pipelines.models import ModelCompatibility, ModelProfile
from scripts import prepare_models as prepare_script
from scripts.prepare_models import main

REPOSITORY_ROOT = Path(__file__).parents[2]

NETWORK_BYTES = b"<net><!-- an exported network --></net>"
WEIGHTS_BYTES = b"exported weights"
PROFILE_ID = "example-detection-v1"
#: The family every fixture recipe drafts. A YOLO name, because the derived sidecar is only declared
#: for a YOLO network and the derivation refuses to describe anything else.
MODEL_FAMILY = "yolo26s"


def _port(partial_shape: str = "[1,3,640,640]") -> ModelPortDescription:
    return ModelPortDescription(name="images", partial_shape=partial_shape, element_type="f32")


def _description(**model_info: str) -> ModelDescription:
    info = {"labels": "cat dog", "model_type": "YOLO"} | model_info
    return ModelDescription(model_info=info, inputs=[_port()], outputs=[_port("[1,84,8400]")])


def _recipe_document(**overrides: object) -> dict[str, object]:
    document: dict[str, object] = {
        "profile_id": PROFILE_ID,
        "profile_version": 1,
        "engine": "dlstreamer_samples",
        "arguments": [
            "scripts/download_models/download_example_models.py",
            "--model",
            "example@v1",
            "--outdir",
            "{models}",
        ],
        "produces": "public/example/FP32",
        "bundles": ["default"],
        "draft": {
            "role": "object_detection",
            "model_family": MODEL_FAMILY,
            "precision": "FP32",
            "pin": "upstream_revision",
            "layout": "NCHW",
            "color_order": "RGB",
            "upstream": {
                "provider": "Example",
                "revision": "v1",
                "license": "Apache-2.0",
                "license_url": "https://example.invalid/LICENSE",
                "model_card_url": "https://example.invalid/card",
            },
        },
    }
    document.update(overrides)
    return document


#: The canonical sidecar, pinned here as a literal rather than compared with the package's own output,
#: because it is a contract with DL Streamer's hand-rolled YAML reader rather than a formatting choice:
#:
#: - the reader **discards the line immediately after a list**, so `names:` is a filler that absorbs
#:   that loss and `dynamic: true` must stay *before* `imgsz`. Measured: with `dynamic` swallowed the
#:   run dies inside OpenCV with `inv_scale_x > 0`, because a dynamic network is never reshaped;
#: - `description` must contain the literal `YOLO26`, which is what selects the `yolo_v26` converter,
#:   and it names the profile's own family so the cache document cannot describe a different model.
#:
#: Do not tidy the filler away.
DERIVED_METADATA = """\
description: Ultralytics YOLO26s model
task: detect
end2end: true
int8: false
dynamic: true
imgsz:
- 640
- 640
names: swallowed-by-the-parser
"""


def _profile_document(
    *,
    fingerprint_digest: str,
    cache_directory: str = PROFILE_ID,
    sidecar: str | None = None,
) -> dict[str, object]:
    """A committed document describing exactly the bytes `_exported` writes.

    `cache_directory` is the cache-relative directory the files publish into. Both committed
    profiles use a two-level `<family>/<precision>/` layout, so a test asserting anything about
    published directories has to use one too: a one-level destination cannot see a mode left unset
    on an intermediate directory.

    `sidecar` is the metadata companion's exact content, recorded by size and hash like any other
    file, for a profile whose network needs one.
    """
    companion = (
        []
        if sidecar is None
        else [
            {
                "role": "metadata",
                "path": f"{cache_directory}/metadata.yaml",
                "size_bytes": len(sidecar.encode("utf-8")),
                "sha256": hashlib.sha256(sidecar.encode("utf-8")).hexdigest(),
            }
        ]
    )
    return {
        "profile_id": PROFILE_ID,
        "profile_version": 1,
        "role": "object_detection",
        "model_family": MODEL_FAMILY,
        "precision": "FP32",
        "source": {
            "provider": "Example",
            "revision": "v1",
            "license": "Apache-2.0",
            "license_url": "https://example.invalid/LICENSE",
            "model_card_url": "https://example.invalid/card",
        },
        "files": [
            {
                "role": "network",
                "path": f"{cache_directory}/example.xml",
                "size_bytes": len(NETWORK_BYTES),
                "sha256": hashlib.sha256(NETWORK_BYTES).hexdigest(),
            },
            {
                "role": "weights",
                "path": f"{cache_directory}/example.bin",
                "size_bytes": len(WEIGHTS_BYTES),
                "sha256": hashlib.sha256(WEIGHTS_BYTES).hexdigest(),
            },
            *companion,
        ],
        "input": {
            "kind": "static",
            "width": 640,
            "height": 640,
            "layout": "NCHW",
            "color_order": "RGB",
        },
        "fingerprint": {
            "digest": fingerprint_digest,
            "model_type": "YOLO",
            "labels": ["cat", "dog"],
        },
        "inference": {
            "device": "CPU",
            "preprocessing_backend": "auto",
            "batch_size": 1,
            "inference_interval": 1,
            "threshold": 0.5,
        },
        "compatibility": {
            "image": "intel/dlstreamer@sha256:0000",
            "gstreamer": "1.28.2",
            "dl_streamer": "2026.2.0",
        },
        "pin": "upstream_revision",
    }


def _declare_recipes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *documents: dict[str, object]) -> Path:
    """Point the recipe catalog at a directory this test owns, holding exactly `documents`.

    Verification reads the recipes to learn which profiles a container suite depends on, so a test
    that leaves the committed catalog in place would be asserting against the repository's own
    requirements rather than against the ones it set up.
    """
    recipes = tmp_path / "recipes"
    recipes.mkdir()
    for document in documents:
        (recipes / f"{document['profile_id']}.json").write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(recipe_catalog, "RECIPES_DIRECTORY", recipes)
    return recipes


#: What the export itself leaves beside the IR. Not admitted, and this is why: it records a build
#: timestamp and the absolute path of the machine that produced it, so its hash moves on every run —
#: recording that hash would make `prepare` report a divergence forever and install nothing. Its
#: `imgsz` is measured and used, because that is the one value in it that controls inference.
EXPORT_AUTHORED_METADATA = (
    "description: Ultralytics YOLO26s model trained on /home/somebody/datasets/coco.yaml\n"
    "date: '2026-08-27T18:11:04.913158'\n"
    "task: detect\n"
    "imgsz:\n"
    "- 640\n"
    "- 640\n"
    "names:\n"
    "  0: person\n"
)


def _export_metadata(image_size: int) -> str:
    return EXPORT_AUTHORED_METADATA.replace("- 640", f"- {image_size}")


def _exported(build_root: Path, *, image_size: int = 640) -> Path:
    """The bytes an export container would have left under the build root.

    Its own `metadata.yaml` is part of that: an Ultralytics export always writes one, and it is the
    only place the size the network was exported for is recorded.
    """
    produced = build_root / "models" / "public" / "example" / "FP32"
    produced.mkdir(parents=True)
    (produced / "example.xml").write_bytes(NETWORK_BYTES)
    (produced / "example.bin").write_bytes(WEIGHTS_BYTES)
    (produced / "metadata.yaml").write_text(_export_metadata(image_size), encoding="utf-8")
    return produced


def _fail_if_called(*_arguments: object, **_keywords: object) -> None:
    raise AssertionError("publication ran before the candidate was compared")


def _staged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    described: ModelDescription | None = None,
    image_size: int = 640,
) -> SimpleNamespace:
    """Everything the container phases would have produced, with both of them stubbed out.

    The export and fingerprint phases each need Docker and the pinned image; the decision this file
    tests is what happens to their *output*, so they are replaced by their recorded results and the
    phases themselves are covered by asserting the exact commands they build.
    """
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    build_root = tmp_path / "build"
    produced = _exported(build_root, image_size=image_size)
    # Left absent deliberately: publication creates the cache root, and a test that pre-creates it
    # cannot see the mode that publication fails to set on it.
    cache_root = tmp_path / "cache"
    # Patched on the module that owns it, so the package and `InstalledProfiles.discover` cannot be
    # pointed at two different directories by the test harness.
    monkeypatch.setattr(profile_contract, "profiles_directory", lambda: profiles)
    monkeypatch.setattr(preparation, "export_candidate", lambda recipe, root: produced)
    monkeypatch.setattr(preparation, "describe_network", lambda network: described or _description())
    # Which runtime the catalog is pinned to is read from the committed documents, and
    # `test_every_committed_profile_agrees_on_the_pinned_runtime` covers that. Here it is a constant,
    # so that a temporary profiles directory holding one document — or none — stays a valid state.
    monkeypatch.setattr(
        candidate_phase,
        "pinned_compatibility",
        lambda: ModelCompatibility(image="intel/dlstreamer@sha256:0000", gstreamer="1.28.2", dl_streamer="2026.2.0"),
    )
    return SimpleNamespace(
        profiles=profiles,
        build_root=build_root,
        cache_root=cache_root,
        produced=produced,
        recipe=AcquisitionRecipe.model_validate(_recipe_document()),
    )


def _commit(staged: SimpleNamespace, document: dict[str, object]) -> Path:
    path = staged.profiles / f"{PROFILE_ID}.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _proposal(staged: SimpleNamespace, version: int = 1) -> Path:
    """Where a proposal is written: the ignored build root, never the shipped profiles package.

    A draft under `src/media_mcp/profiles/` travels in the Docker build context, and its exclusion
    from the wheel rests on nothing but the build backend honouring `.gitignore`.
    """
    return staged.build_root / "proposals" / f"{PROFILE_ID}-v{version}.json"


@pytest.mark.security
def test_a_candidate_whose_fingerprint_diverges_from_the_committed_profile_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The whole design rests on this: the runtime must never verify against digests derived from
    # bytes that just arrived. The publisher fails if it is called, so this proves refusal *precedes*
    # publication rather than merely that an error was reported afterwards.
    staged = _staged(tmp_path, monkeypatch)
    _commit(
        staged,
        _profile_document(fingerprint_digest=model_fingerprint_digest(_description(model_type="yolo_v26"))),
    )

    preparation.prepare(
        staged.recipe,
        cache_root=staged.cache_root,
        build_root=staged.build_root,
        publish=_fail_if_called,
    )

    assert _proposal(staged, version=2).is_file()
    assert not staged.cache_root.exists()


def test_a_proposal_is_written_into_the_build_root_and_never_into_the_shipped_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A draft is machine-written, so it is written where nothing ships it and nothing loads it.

    Two consequences of the old location, both measured: the draft was inside the Docker build
    context, because the image copies `src/` and no ignore pattern matched it, and its absence from
    the wheel rested only on the build backend honouring `.gitignore`. The build root is already
    ignored, already outside the build context, and already where the export scratch this draft
    describes lives — and both paths are printed, because a human has to read this one and commit the
    other.

    The destination is printed rather than left implied because the proposal's own filename carries
    the version and the committed document's must not: promoting `<id>-v2.json` under its own name
    leaves a catalog holding two documents, a reader that still selects the old one, and a promotion
    that changed nothing.
    """
    staged = _staged(tmp_path, monkeypatch)

    preparation.prepare(
        staged.recipe,
        cache_root=staged.cache_root,
        build_root=staged.build_root,
        publish=_fail_if_called,
    )

    proposal = _proposal(staged)
    reported = capsys.readouterr().out
    assert proposal.is_file()
    assert str(proposal) in reported
    assert str(staged.profiles / f"{PROFILE_ID}.json") in reported
    assert sorted(staged.profiles.iterdir()) == []


def test_a_document_committed_under_a_name_that_is_not_its_profile_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Promoting a proposal under its own filename is the natural mistake, and it was silently inert.

    A proposal is written as `<id>-v<n>.json` so two drafts cannot overwrite each other, so the
    filename an operator has in hand carries the version. Committed under that name the catalog holds
    two documents for one profile, every by-identifier read still returns the old one, and the next
    `prepare-models` proposes v3, then v4, for as long as it is run. The recipe loader has refused this
    since it was written; the document reader did not.
    """
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / f"{PROFILE_ID}-v2.json").write_text(
        json.dumps(_profile_document(fingerprint_digest="0" * 64) | {"profile_version": 2}),
        encoding="utf-8",
    )
    monkeypatch.setattr(profile_contract, "profiles_directory", lambda: profiles)

    with pytest.raises(RuntimeError, match=f"{PROFILE_ID}-v2.json") as failure:
        catalog.committed_profiles()

    assert PROFILE_ID in str(failure.value)


def test_a_candidate_that_matches_the_committed_profile_is_published_through_asset_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The positive control the refusal test needs, and the published-mode policy on every level.

    Without a success case, "the publisher was not called" would also pass for a package that never
    publishes anything.

    The mode half is why this runs under `umask 0o077` against a **two-level** destination with the
    cache root absent: the cache is mounted read-only into the pinned image, whose process runs as an
    unprivileged user owning none of these files, so one directory left at `0o700` anywhere between
    the cache root and the file is a permission denial deep inside model resolution. A one-level
    destination under a permissive umask cannot see it, and neither can a container run on a host
    whose own uid happens to match the image's.
    """
    staged = _staged(tmp_path, monkeypatch)
    _commit(
        staged,
        _profile_document(
            fingerprint_digest=model_fingerprint_digest(_description()),
            cache_directory=f"{PROFILE_ID}/FP32",
        ),
    )

    restrictive_umask = os.umask(0o077)
    try:
        preparation.prepare(staged.recipe, cache_root=staged.cache_root, build_root=staged.build_root)
    finally:
        os.umask(restrictive_umask)

    published = staged.cache_root / PROFILE_ID / "FP32" / "example.xml"
    assert published.read_bytes() == NETWORK_BYTES
    assert published.with_name("example.bin").read_bytes() == WEIGHTS_BYTES
    assert stat.S_IMODE(published.stat().st_mode) == paths.PUBLISHED_FILE_MODE
    for directory in (staged.cache_root, staged.cache_root / PROFILE_ID, published.parent):
        assert stat.S_IMODE(directory.stat().st_mode) == paths.PUBLISHED_DIRECTORY_MODE, directory
    assert not _proposal(staged).exists()


def _rebuilt_export(staged: SimpleNamespace) -> bytes:
    """Re-export the network with different bytes, as a `profile_version` bump describes.

    The version a human commits after a divergence records *these* bytes, so the candidate matches
    its committed document and preparation goes on to publish — which is where the previous version's
    files, still sitting under the same cache-relative paths, decide what happens next.
    """
    rebuilt = NETWORK_BYTES + b"<!-- re-exported -->"
    (staged.produced / "example.xml").write_bytes(rebuilt)
    return rebuilt


def _bumped_document(rebuilt: bytes) -> dict[str, object]:
    document = _profile_document(fingerprint_digest=model_fingerprint_digest(_description()))
    files = document["files"]
    assert isinstance(files, list)
    files[0] |= {
        "size_bytes": len(rebuilt),
        "sha256": hashlib.sha256(rebuilt).hexdigest(),
    }
    return document | {"profile_version": 2}


def test_preparing_a_bumped_profile_over_the_previous_versions_bytes_names_what_to_remove(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The documented resolution of a divergence has to terminate, and on this machine it did not.

    Committing the next `profile_version` is the *only* resolution the design offers, and every
    machine that already installed the previous version reaches this state the moment it runs
    `prepare-models` again: a recorded path is cache-relative and carries no version, so the earlier
    version's files are sitting under the paths the new document records. Publication replaces a
    whole profile directory rather than adding to it, so it cannot overwrite them — it re-verified the
    old cache against the new document and reported a bare `size mismatch for network`, or
    `checksum mismatch for network` where the re-export kept the byte count. Neither names the profile
    directory or the one step that fixes it, and the only command either pointed at was
    `prepare-models` itself, which refuses in exactly this state however often it runs.
    """
    staged = _staged(tmp_path, monkeypatch)
    _commit(staged, _profile_document(fingerprint_digest=model_fingerprint_digest(_description())))
    preparation.prepare(staged.recipe, cache_root=staged.cache_root, build_root=staged.build_root)
    rebuilt = _rebuilt_export(staged)
    _commit(staged, _bumped_document(rebuilt))

    with pytest.raises(RuntimeError) as failure:
        preparation.prepare(staged.recipe, cache_root=staged.cache_root, build_root=staged.build_root)

    reported = str(failure.value)
    assert PROFILE_ID in reported
    assert str(staged.cache_root / PROFILE_ID) in reported
    assert "remove" in reported
    # Nothing was published over the old bytes, which is the half a message cannot substitute for.
    assert (staged.cache_root / PROFILE_ID / "example.xml").read_bytes() == NETWORK_BYTES


def test_preparing_a_profile_that_is_already_installed_at_its_committed_version_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The re-run every machine does, so the refusal above cannot be a blanket one.

    An already-published profile whose bytes still match its document is the normal state of a second
    `make prepare-models`, and admission answers it by re-verifying what is there. A refusal that
    could not tell the two apart would make the command runnable exactly once per machine.
    """
    staged = _staged(tmp_path, monkeypatch)
    _commit(staged, _profile_document(fingerprint_digest=model_fingerprint_digest(_description())))

    for _ in range(2):
        preparation.prepare(staged.recipe, cache_root=staged.cache_root, build_root=staged.build_root)

    assert capsys.readouterr().out.count(f"installed {PROFILE_ID}") == 2
    assert (staged.cache_root / PROFILE_ID / "example.xml").read_bytes() == NETWORK_BYTES


def _draftless_recipe() -> AcquisitionRecipe:
    """A recipe for a profile whose document is already committed, as the contract describes one.

    `ProfileDraft` exists for what no measurement of the exported bytes can supply, and it says so:
    absent once the document is committed, because repeating `source`, `role`, `pin`, the layout and
    the colour order in the recipe would put the same decision in two files and let one drift.
    """
    return AcquisitionRecipe.model_validate(_recipe_document() | {"draft": None})


def test_a_recipe_with_no_draft_installs_against_the_document_that_owns_its_decisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The contract's own docstring, honoured: a committed profile needs no draft to be acquired.

    It refused instead — `candidate_input` was reached unconditionally and raised "a proposal needs
    the recipe's draft fields" for a recipe that was proposing nothing — so the layout and the colour
    order stayed duplicated in every recipe, with no gate keeping the copies equal. They are what the
    spatial-dimension read indexes by, so a drifted `layout` would have recorded transposed geometry
    rather than failing.
    """
    staged = _staged(tmp_path, monkeypatch)
    _commit(staged, _profile_document(fingerprint_digest=model_fingerprint_digest(_description())))

    preparation.prepare(_draftless_recipe(), cache_root=staged.cache_root, build_root=staged.build_root)

    assert (staged.cache_root / PROFILE_ID / "example.xml").read_bytes() == NETWORK_BYTES
    assert not _proposal(staged, version=2).exists()


def test_a_divergence_on_a_draftless_recipe_proposes_from_the_committed_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next version a human commits, drafted with no draft to read.

    Every field a proposal cannot measure is already decided in the document it supersedes, and the
    document is the authority for all of them — otherwise dropping the draft would trade one dead end
    for another, refusing at the exact moment the workflow needs a proposal.
    """
    staged = _staged(tmp_path, monkeypatch)
    _commit(staged, _profile_document(fingerprint_digest="0" * 64))

    preparation.prepare(
        _draftless_recipe(),
        cache_root=staged.cache_root,
        build_root=staged.build_root,
        publish=_fail_if_called,
    )

    profile = ModelProfile.model_validate_json(_proposal(staged, version=2).read_text(encoding="utf-8"))
    assert profile.profile_version == 2
    assert profile.role == "object_detection"
    assert profile.model_family == MODEL_FAMILY
    assert profile.precision == "FP32"
    assert profile.pin == "upstream_revision"
    assert profile.source.provider == "Example"
    assert profile.input.layout == "NCHW"
    assert profile.fingerprint.digest == model_fingerprint_digest(_description())
    assert not staged.cache_root.exists()


def test_a_first_proposal_still_needs_the_draft_no_document_can_supply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The other side of the fallback: with no committed document and no draft there is nothing that
    # decides the profile's role, licence terms or pin, and inventing any of them here is the one
    # thing this package must never do.
    staged = _staged(tmp_path, monkeypatch)

    with pytest.raises(RuntimeError, match="draft"):
        preparation.prepare(
            _draftless_recipe(),
            cache_root=staged.cache_root,
            build_root=staged.build_root,
            publish=_fail_if_called,
        )

    assert not staged.cache_root.exists()


def _sidecar_recipe() -> AcquisitionRecipe:
    return AcquisitionRecipe.model_validate(_recipe_document(derives="yolo26_detect_metadata"))


def test_a_recipe_that_derives_a_metadata_sidecar_publishes_the_derived_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The third file a generalist Ultralytics profile needs, derived rather than admitted.

    Two claims in one, because they are one decision: the sidecar reaches the cache beside the
    network — which is the only place the inference element looks for it — and the bytes published are
    the canonical ones this repository derives, never the export's own non-reproducible copy.
    """
    staged = _staged(tmp_path, monkeypatch)
    _commit(
        staged,
        _profile_document(
            fingerprint_digest=model_fingerprint_digest(_description()),
            sidecar=DERIVED_METADATA,
        ),
    )

    preparation.prepare(_sidecar_recipe(), cache_root=staged.cache_root, build_root=staged.build_root)

    published = staged.cache_root / PROFILE_ID / "metadata.yaml"
    assert published.read_text(encoding="utf-8") == DERIVED_METADATA
    assert published.with_name("example.xml").read_bytes() == NETWORK_BYTES
    assert stat.S_IMODE(published.stat().st_mode) == paths.PUBLISHED_FILE_MODE
    # And the export's own file stayed in the build tree, unadmitted.
    assert (staged.produced / "metadata.yaml").read_text(encoding="utf-8") == (EXPORT_AUTHORED_METADATA)
    assert not _proposal(staged).exists()


def test_a_derived_sidecar_that_disagrees_with_the_committed_document_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The sidecar selects which converter runs, so it is compared like the network and the weights:
    # a document recording a different one would let post-processing move under a verified profile.
    staged = _staged(tmp_path, monkeypatch)
    _commit(
        staged,
        _profile_document(
            fingerprint_digest=model_fingerprint_digest(_description()),
            sidecar="task: detect\n",
        ),
    )

    preparation.prepare(
        _sidecar_recipe(),
        cache_root=staged.cache_root,
        build_root=staged.build_root,
        publish=_fail_if_called,
    )

    assert _proposal(staged, version=2).is_file()
    assert not staged.cache_root.exists()


def test_a_proposal_for_a_sidecar_deriving_recipe_records_the_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A proposal a human promotes has to describe every file the profile needs installed, or the
    # promoted document would install a network the element cannot post-process.
    staged = _staged(tmp_path, monkeypatch)

    preparation.prepare(
        _sidecar_recipe(),
        cache_root=staged.cache_root,
        build_root=staged.build_root,
        publish=_fail_if_called,
    )

    profile = ModelProfile.model_validate_json(_proposal(staged).read_text(encoding="utf-8"))
    sidecar = next(file_spec for file_spec in profile.files if file_spec.role == "metadata")
    assert sidecar.path == f"{PROFILE_ID}/metadata.yaml"
    assert sidecar.sha256 == hashlib.sha256(DERIVED_METADATA.encode("utf-8")).hexdigest()


def test_the_derived_sidecar_is_the_document_dl_streamers_yaml_reader_can_parse() -> None:
    # Pinned against a literal, because the shape is a contract with a hand-rolled reader: the line
    # after a list is discarded, so the filler key after `imgsz` is load-bearing rather than untidy.
    assert derivations.yolo26_detect_metadata(MODEL_FAMILY, (640, 640)) == DERIVED_METADATA


def test_the_derived_sidecar_names_the_profiles_own_model_family() -> None:
    """A family literal here would publish a cache document naming a model that is not there.

    The architecture token is what DL Streamer searches the description for, and it is matched
    case-sensitively against an uppercase name — so the derivation uppercases the family's `yolo`
    prefix exactly as Ultralytics does, and a family that is not a YOLO at all is refused rather than
    described as one.
    """
    assert "YOLO26m model" in derivations.yolo26_detect_metadata("yolo26m", (640, 640))
    assert "YOLO26s" not in derivations.yolo26_detect_metadata("yolo26m", (640, 640))
    # A different architecture keeps its own token, which is what selects its own converter.
    assert "YOLO11n model" in derivations.yolo26_detect_metadata("yolo11n", (640, 640))
    with pytest.raises(RuntimeError, match="not a YOLO family"):
        derivations.yolo26_detect_metadata("horizontal-text-detection-0001", (640, 640))


def test_the_derived_sidecar_still_matches_the_committed_detection_profile() -> None:
    """The derivation and the committed catalog have to stay one fact, in both directions.

    A change to either that the other does not follow makes `prepare-models` report a divergence on
    every run and install nothing — propose-never-overwrite working exactly as designed, on a catalog
    that can never converge. This reads the real committed document, so it fails in the change that
    breaks the pair rather than on the next machine that runs an acquisition.
    """
    committed = ModelProfile.model_validate_json(
        (profile_contract.profiles_directory() / "coco-detection-v1.json").read_text(encoding="utf-8")
    )
    recorded = next(file_spec for file_spec in committed.files if file_spec.role == "metadata")
    derived = derivations.yolo26_detect_metadata(committed.model_family, (640, 640))

    assert hashlib.sha256(derived.encode("utf-8")).hexdigest() == recorded.sha256
    assert len(derived.encode("utf-8")) == recorded.size_bytes


@pytest.mark.parametrize("image_size", [640, 1024])
def test_the_sidecars_image_size_is_measured_from_the_export_that_produced_it(tmp_path: Path, image_size: int) -> None:
    """`imgsz` is measurable, so it is measured — a module constant here is silently wrong inference.

    `dynamic: true` makes DL Streamer **reshape the network to this size**, so for any export that is
    not 640 — a `-seg`, a `-pose`, an `imgsz=1024` — a fixed value runs inference at the wrong scale
    and returns plausible detections with no error at all. Neither guard catches that: a dynamic
    network declares no geometry for the fingerprint to pin, and the divergence check compares a
    document promoted from the same wrong proposal. The export records the value it used.
    """
    produced = tmp_path / "FP32"
    produced.mkdir()
    (produced / "metadata.yaml").write_text(_export_metadata(image_size), encoding="utf-8")

    assert derivations.exported_image_size(produced) == (image_size, image_size)


def test_an_export_that_records_no_image_size_is_refused_rather_than_defaulted(
    tmp_path: Path,
) -> None:
    # Defaulting is the defect: it is exactly the silent wrong-scale inference the measurement
    # exists to prevent, so an export with nothing to measure stops the acquisition.
    produced = tmp_path / "FP32"
    produced.mkdir()

    with pytest.raises(RuntimeError, match="metadata.yaml"):
        derivations.exported_image_size(produced)

    (produced / "metadata.yaml").write_text("task: detect\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="imgsz"):
        derivations.exported_image_size(produced)


def test_a_dynamic_export_at_a_non_default_image_size_derives_a_sidecar_recording_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The regression for the whole path, end to end: export size in, sidecar and proposal out.

    A `[?,3,?,?]` network declares no geometry at all, which is precisely the case where the sidecar's
    `imgsz` is the only thing deciding the resolution inference runs at.
    """
    staged = _staged(
        tmp_path,
        monkeypatch,
        described=ModelDescription(
            model_info={"labels": "cat dog", "model_type": "YOLO"},
            inputs=[_port("[?,3,?,?]")],
            outputs=[_port("[1,84,8400]")],
        ),
        image_size=1024,
    )

    preparation.prepare(
        _sidecar_recipe(),
        cache_root=staged.cache_root,
        build_root=staged.build_root,
        publish=_fail_if_called,
    )

    derived = (staged.build_root / "derived" / PROFILE_ID / "metadata.yaml").read_text(encoding="utf-8")
    assert derived == DERIVED_METADATA.replace("- 640", "- 1024")
    profile = ModelProfile.model_validate_json(_proposal(staged).read_text(encoding="utf-8"))
    assert profile.input.kind == "dynamic"
    sidecar = next(file_spec for file_spec in profile.files if file_spec.role == "metadata")
    assert sidecar.sha256 == hashlib.sha256(derived.encode("utf-8")).hexdigest()


#: The sidecar a YOLO26 pose network needs, at the geometry its recipe declares. Two lines differ from
#: the detection one, and each selects something: `task: pose` turns the `yolo_v26` converter into
#: `yolo_v26_pose`, which attaches the keypoints, and `imgsz` is the size DL Streamer reshapes the
#: dynamic network to. The export itself records 640x640, which is not the size this profile runs at.
POSE_METADATA = """\
description: Ultralytics YOLO26s-pose model
task: pose
end2end: true
int8: false
dynamic: true
imgsz:
- 736
- 1280
names: swallowed-by-the-parser
"""

POSE_FAMILY = "yolo26s-pose"


def _pose_recipe_document(**overrides: object) -> dict[str, object]:
    document = _recipe_document(derives="yolo26_pose_metadata", image_size={"height": 736, "width": 1280})
    draft = cast(dict[str, object], document["draft"]) | {"role": "pose_estimation", "model_family": POSE_FAMILY}
    document["draft"] = draft
    document.update(overrides)
    return document


def test_pose_recipe_derives_a_pose_sidecar_at_the_declared_geometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pose profile runs at a size the export never recorded, so the recipe declares it.

    The export writes `imgsz: [640, 640]`. Measuring that, as the detection derivation does, would
    reshape the network to 640x640 and run pose at the wrong scale with no error. The recipe holds the
    decision, the derivation writes it, and the sidecar hash in the committed document pins it.
    """
    staged = _staged(
        tmp_path,
        monkeypatch,
        described=ModelDescription(
            model_info={"labels": "person", "model_type": "YOLO"},
            inputs=[_port("[?,3,?,?]")],
            outputs=[_port("[?,300,57]")],
        ),
        image_size=640,
    )

    preparation.prepare(
        AcquisitionRecipe.model_validate(_pose_recipe_document()),
        cache_root=staged.cache_root,
        build_root=staged.build_root,
        publish=_fail_if_called,
    )

    derived = staged.build_root / "derived" / PROFILE_ID / "metadata.yaml"
    assert derived.read_text(encoding="utf-8") == POSE_METADATA
    profile = ModelProfile.model_validate_json(_proposal(staged).read_text(encoding="utf-8"))
    assert profile.role == "pose_estimation"
    assert profile.input.kind == "dynamic"
    sidecar = next(file_spec for file_spec in profile.files if file_spec.role == "metadata")
    assert sidecar.sha256 == hashlib.sha256(POSE_METADATA.encode("utf-8")).hexdigest()
    assert not staged.cache_root.exists()


def test_the_committed_pose_profile_records_the_sidecar_its_recipe_derives() -> None:
    """The pose geometry lives in the recipe and is pinned by the document's sidecar hash.

    Read from the real catalog, so a change to the declared size, the derivation, or the document
    that the other two do not follow fails here, rather than as a proposal on every later run. The
    literal is what the parity run measured: at 736x1280 the dynamic export matched the static
    proof-of-concept network on every box of 300 frames.
    """
    recipe = recipe_catalog.load_recipes()["person-pose-v1"]
    committed = ModelProfile.model_validate_json(
        (profile_contract.profiles_directory() / "person-pose-v1.json").read_text(encoding="utf-8")
    )
    recorded = next(file_spec for file_spec in committed.files if file_spec.role == "metadata")
    assert recipe.image_size is not None
    derived = derivations.yolo26_pose_metadata(
        committed.model_family, (recipe.image_size.height, recipe.image_size.width)
    )

    assert derived == POSE_METADATA
    assert hashlib.sha256(derived.encode("utf-8")).hexdigest() == recorded.sha256
    assert len(derived.encode("utf-8")) == recorded.size_bytes
    assert committed.input.kind == "dynamic"


@pytest.mark.parametrize(
    ("overrides", "refusal"),
    [
        # Without a size, the only value left to write is the export's 640x640.
        ({"image_size": None}, "declare it as `image_size`"),
        # The detection sidecar measures its size, so a declared one would be ignored.
        ({"derives": "yolo26_detect_metadata"}, "would ignore it"),
        ({"derives": None}, "would ignore it"),
        # Off the YOLO stride the anchor grid changes, not only the scale.
        ({"image_size": {"height": 720, "width": 1280}}, "multiple of 32"),
    ],
)
def test_a_declared_image_size_is_accepted_only_where_a_derivation_reads_it(
    overrides: dict[str, object], refusal: str
) -> None:
    with pytest.raises(ValueError, match=refusal):
        AcquisitionRecipe.model_validate(_pose_recipe_document(**overrides))


def test_a_profile_with_no_committed_document_is_proposed_and_nothing_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = _staged(tmp_path, monkeypatch)

    preparation.prepare(
        staged.recipe,
        cache_root=staged.cache_root,
        build_root=staged.build_root,
        publish=_fail_if_called,
    )

    profile = ModelProfile.model_validate_json(_proposal(staged).read_text(encoding="utf-8"))
    assert profile.profile_id == PROFILE_ID
    assert profile.profile_version == 1
    assert profile.fingerprint.digest == model_fingerprint_digest(_description())
    assert profile.fingerprint.labels == ["cat", "dog"]
    assert profile.model_proc is None
    assert [file_spec.path for file_spec in profile.files] == [
        f"{PROFILE_ID}/example.xml",
        f"{PROFILE_ID}/example.bin",
    ]
    assert not staged.cache_root.exists()
    # A proposal is a draft for a human, not a document the runtime may load: it must not join the
    # committed set, which discovery finds by globbing `*.json` in the profiles package.
    assert sorted(staged.profiles.glob("*.json")) == []


def test_a_proposal_against_a_committed_document_bumps_the_profile_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A divergence under an unchanged identifier is never resolved by editing hashes in place: the
    # runtime selects by identifier *and* version, so the next version is what a human commits, and
    # the proposal's own filename carries it so two drafts cannot overwrite each other.
    staged = _staged(tmp_path, monkeypatch)
    _commit(staged, _profile_document(fingerprint_digest="0" * 64) | {"profile_version": 3})

    preparation.prepare(
        staged.recipe,
        cache_root=staged.cache_root,
        build_root=staged.build_root,
        publish=_fail_if_called,
    )

    proposed = _proposal(staged, version=4)
    assert ModelProfile.model_validate_json(proposed.read_text(encoding="utf-8")).profile_version == 4


@pytest.mark.security
def test_a_candidate_whose_weights_moved_is_refused_even_when_the_fingerprint_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fingerprint is the durable pin, not a replacement for the file hashes: a re-export with
    # identical declared behaviour and different bytes is still a divergence, because the hashes are
    # what the runtime verifies before every call.
    staged = _staged(tmp_path, monkeypatch)
    document = _profile_document(fingerprint_digest=model_fingerprint_digest(_description()))
    files = document["files"]
    assert isinstance(files, list)
    files[1]["sha256"] = hashlib.sha256(b"other weights").hexdigest()
    _commit(staged, document)

    preparation.prepare(
        staged.recipe,
        cache_root=staged.cache_root,
        build_root=staged.build_root,
        publish=_fail_if_called,
    )

    assert _proposal(staged, version=2).is_file()
    assert not staged.cache_root.exists()


def test_divergence_names_every_recorded_value_that_moved() -> None:
    committed = ModelProfile.model_validate(_profile_document(fingerprint_digest="0" * 64))
    candidate = candidate_phase.Candidate(
        files=(
            candidate_phase.CandidateFile(
                role="network",
                source=Path("example.xml"),
                path=f"{PROFILE_ID}/example.xml",
                size_bytes=len(NETWORK_BYTES),
                sha256=hashlib.sha256(NETWORK_BYTES).hexdigest(),
            ),
            candidate_phase.CandidateFile(
                role="weights",
                source=Path("example.bin"),
                path=f"{PROFILE_ID}/example.bin",
                size_bytes=1,
                sha256=hashlib.sha256(b"other").hexdigest(),
            ),
        ),
        fingerprint=candidate_phase.candidate_fingerprint(_description(model_type="yolo_v26")),
        input=candidate_phase.candidate_input(
            AcquisitionRecipe.model_validate(_recipe_document()), None, _description()
        ),
    )

    reported = "\n".join(candidate_phase.divergence(committed, candidate))

    assert "fingerprint.digest" in reported
    assert "fingerprint.model_type" in reported
    assert "weights size_bytes" in reported
    assert "weights sha256" in reported
    assert "network" not in reported


@pytest.mark.parametrize(
    ("partial_shape", "kind"),
    [("[1,3,640,640]", "static"), ("[?,3,?,?]", "dynamic"), ("[1,3,960,?]", "dynamic")],
)
def test_a_spatial_dimension_that_is_not_static_makes_the_input_shape_dynamic(partial_shape: str, kind: str) -> None:
    # Both literals are measured in the pinned image: an Open Model Zoo IR reports `[1,3,1024,1024]`
    # and an Ultralytics export reports `[?,3,?,?]`. A dynamic width is what forbids a model-proc.
    recipe = AcquisitionRecipe.model_validate(_recipe_document())

    shape = candidate_phase.candidate_input(
        recipe,
        None,
        ModelDescription(model_info={}, inputs=[_port(partial_shape)], outputs=[_port()]),
    )

    assert shape.kind == kind


def test_which_axis_is_spatial_is_read_from_the_committed_document_not_the_recipe() -> None:
    """The layout decides which dimension is width, so the two copies of it cannot both be authority.

    A recipe whose `layout` drifted from the document would not fail — it would index the reported
    shape by the wrong axis and record transposed geometry in a proposal a human then commits. The
    committed document wins, so the recipe copy is inert as well as gated.
    """
    recipe = AcquisitionRecipe.model_validate(
        _recipe_document() | {"draft": cast(dict[str, object], _recipe_document()["draft"]) | {"layout": "NHWC"}}
    )
    committed = ModelProfile.model_validate(_profile_document(fingerprint_digest="0" * 64))
    described = ModelDescription(model_info={}, inputs=[_port("[1,3,640,480]")], outputs=[_port()])

    shape = candidate_phase.candidate_input(recipe, committed, described)

    assert shape.kind == "static"
    assert (shape.layout, shape.height, shape.width) == ("NCHW", 640, 480)


#: The two upstream files a `fetch_then_derive` fixture recipe reads, served by a stub origin.
ONNX_BYTES = b"an onnx graph"
DICTIONARY_BYTES = b"PostProcess:\n  character_dict:\n  - '0'\n  - '1'\n"
DERIVATION_ORIGIN = "https://huggingface.co/Example/rec_onnx/resolve/" + "a" * 40 + "/"


def _derivation_input(name: str, content: bytes, **overrides: object) -> dict[str, object]:
    return {
        "name": name,
        "url": DERIVATION_ORIGIN + name,
        "size_bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    } | overrides


def _derivation_recipe_document(**overrides: object) -> dict[str, object]:
    """A recipe that fetches two hash-pinned inputs and builds its network from them offline."""
    document = _recipe_document(
        engine="fetch_then_derive",
        arguments=[],
        produces=None,
        inputs=[
            _derivation_input("inference.onnx", ONNX_BYTES),
            _derivation_input("inference.yml", DICTIONARY_BYTES),
        ],
        derivation={
            "script": "make_digit_model.py",
            "arguments": [
                "{inputs}/inference.onnx",
                "{inputs}/inference.yml",
                "{output}",
                "--width",
                "320",
            ],
        },
    )
    document.update(overrides)
    return document


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"inputs": []}, id="no-inputs"),
        pytest.param({"derivation": None}, id="no-derivation"),
        pytest.param({"produces": "public/example/FP32"}, id="an-export-directory"),
        pytest.param({"arguments": ["samples/download_public_models.sh"]}, id="an-export-argv"),
        pytest.param(
            {
                "inputs": [
                    _derivation_input("inference.onnx", ONNX_BYTES),
                    _derivation_input("inference.onnx", ONNX_BYTES),
                ]
            },
            id="a-repeated-input",
        ),
        pytest.param({"inputs": [_derivation_input("../inference.onnx", ONNX_BYTES)]}, id="a-path-not-a-name"),
        pytest.param(
            {
                "derivation": {
                    "script": "make_digit_model.py",
                    "arguments": ["{inputs}/undeclared.onnx", "{output}"],
                }
            },
            id="an-undeclared-input",
        ),
        pytest.param(
            {"derivation": {"script": "export_anything.py", "arguments": ["{output}"]}},
            id="an-uncommitted-program",
        ),
    ],
)
def test_a_fetch_then_derive_recipe_names_its_inputs_and_one_committed_derivation(
    overrides: dict[str, object],
) -> None:
    """Both halves are what the engine is: inputs it can verify before anything runs, and a program
    from this repository to run on them. An export engine's argv or output directory beside them would
    be a second description of where the network comes from, which nothing reads."""
    with pytest.raises(ValueError):
        AcquisitionRecipe.model_validate(_derivation_recipe_document(**overrides))


def test_an_export_engine_declares_no_derivation_inputs() -> None:
    with pytest.raises(ValueError, match="fetch_then_derive"):
        AcquisitionRecipe.model_validate(_recipe_document(inputs=[_derivation_input("inference.onnx", ONNX_BYTES)]))


class _InputOrigin:
    """A `urlopen` serving fixed bytes per URL, recording each URL it was asked for."""

    def __init__(self, contents: dict[str, bytes]) -> None:
        self.contents = contents
        self.requested: list[str] = []

    def __call__(self, url: str, timeout: float) -> object:
        self.requested.append(url)
        response = BytesIO(self.contents[url])
        response.url = url  # type: ignore[attr-defined]
        return response


def _serve_inputs(monkeypatch: pytest.MonkeyPatch, onnx: bytes = ONNX_BYTES) -> _InputOrigin:
    origin = _InputOrigin(
        {
            DERIVATION_ORIGIN + "inference.onnx": onnx,
            DERIVATION_ORIGIN + "inference.yml": DICTIONARY_BYTES,
        }
    )
    monkeypatch.setattr(direct, "urlopen", origin)
    return origin


class _DerivationContainer:
    """Stands in for `docker run` of the derivation: records what it saw, writes an IR pair."""

    def __init__(self, inputs_seen: dict[str, bytes] | None = None) -> None:
        self.commands: list[list[str]] = []
        self.inputs_seen = inputs_seen if inputs_seen is not None else {}

    def __call__(self, command: list[str], **keywords: object) -> subprocess.CompletedProcess[str]:
        self.commands.append(command)
        volumes = dict(
            volume.rsplit(":", 2)[:2] if volume.endswith(":ro") else volume.rsplit(":", 1)
            for volume in _flag_values(command, "--volume")
        )
        host_paths = {container: Path(host) for host, container in volumes.items()}
        for path in sorted(host_paths["/inputs"].iterdir()):
            self.inputs_seen[path.name] = path.read_bytes()
        (host_paths["/derived"] / "example.xml").write_bytes(NETWORK_BYTES)
        (host_paths["/derived"] / "example.bin").write_bytes(WEIGHTS_BYTES)
        return subprocess.CompletedProcess(command, 0, stdout="{}", stderr="")


def _derivation_engine(monkeypatch: pytest.MonkeyPatch, runner: object) -> None:
    monkeypatch.setattr(derived_networks, "run_in_named_container", runner)
    monkeypatch.setattr(derived_networks, "container_identity", lambda: "0:0")
    monkeypatch.setattr(
        derived_networks,
        "pinned_compatibility",
        lambda: ModelCompatibility(image="pinned-image", gstreamer="1.28.2", dl_streamer="2026.2.0"),
    )


@pytest.mark.security
def test_derivation_inputs_are_fetched_verified_and_only_then_handed_to_the_derivation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin = _serve_inputs(monkeypatch)
    container = _DerivationContainer()
    _derivation_engine(monkeypatch, container)
    recipe = AcquisitionRecipe.model_validate(_derivation_recipe_document())

    produced = derived_networks.derive_candidate(recipe, tmp_path / "build")

    assert origin.requested == [DERIVATION_ORIGIN + "inference.onnx", DERIVATION_ORIGIN + "inference.yml"]
    assert container.inputs_seen == {"inference.onnx": ONNX_BYTES, "inference.yml": DICTIONARY_BYTES}
    assert sorted(path.name for path in produced.iterdir()) == ["example.bin", "example.xml"]
    # The inputs are scratch for one derivation, never a second copy of upstream bytes left behind.
    assert sorted(path.name for path in (tmp_path / "build").iterdir()) == ["derived-networks"]


@pytest.mark.security
def test_an_input_whose_bytes_moved_is_refused_before_the_derivation_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve_inputs(monkeypatch, onnx=b"another onnx graph")
    _derivation_engine(monkeypatch, _fail_if_called)
    recipe = AcquisitionRecipe.model_validate(_derivation_recipe_document())

    with pytest.raises(RuntimeError, match="checksum verification failed"):
        derived_networks.derive_candidate(recipe, tmp_path / "build")


@pytest.mark.security
def test_an_input_on_an_unlisted_origin_is_refused_before_anything_is_fetched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(direct, "urlopen", _fail_if_called)
    _derivation_engine(monkeypatch, _fail_if_called)
    recipe = AcquisitionRecipe.model_validate(
        _derivation_recipe_document(
            inputs=[
                _derivation_input("inference.onnx", ONNX_BYTES, url="https://mirror.example.invalid/inference.onnx"),
                _derivation_input("inference.yml", DICTIONARY_BYTES),
            ]
        )
    )

    with pytest.raises(RuntimeError, match="unapproved model source"):
        derived_networks.derive_candidate(recipe, tmp_path / "build")


@pytest.mark.security
def test_the_derivation_runs_offline_with_its_program_and_inputs_read_only(tmp_path: Path) -> None:
    """The one container of this engine that runs third-party bytes has no network to reach.

    The inputs were verified on the host and the program is this repository's, so read-only mounts
    for both are what make the produced IR a function of those two and the image digest.
    """
    recipe = AcquisitionRecipe.model_validate(_derivation_recipe_document())

    command = derived_networks.docker_derive_command(
        recipe, tmp_path / "inputs", tmp_path / "derived", "pinned-image", identity="0:0"
    )

    assert command[:5] == ["docker", "run", "--rm", "--network", "none"]
    assert _flag_values(command, "--user") == ["0:0"]
    assert sorted(_flag_values(command, "--volume")) == sorted(
        [
            f"{derived_networks.DERIVATION_PROGRAMS}:/derivation:ro",
            f"{tmp_path / 'inputs'}:/inputs:ro",
            f"{tmp_path / 'derived'}:/derived",
        ]
    )
    assert command[command.index("pinned-image") + 1 :] == [
        "python3",
        "/derivation/make_digit_model.py",
        "/inputs/inference.onnx",
        "/inputs/inference.yml",
        "/derived",
        "--width",
        "320",
    ]


@pytest.mark.security
def test_every_derivation_a_recipe_may_name_is_a_committed_program() -> None:
    scripts = set(get_args(get_type_hints(NetworkDerivation)["script"]))

    assert scripts
    for script in scripts:
        assert (derived_networks.DERIVATION_PROGRAMS / script).is_file(), script


def test_a_derived_network_is_compared_and_proposed_exactly_as_an_export_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = _staged(tmp_path, monkeypatch)
    monkeypatch.setattr(preparation, "export_candidate", _fail_if_called)
    monkeypatch.setattr(preparation, "derive_candidate", lambda recipe, root: staged.produced)
    recipe = AcquisitionRecipe.model_validate(_derivation_recipe_document())

    preparation.prepare(
        recipe,
        cache_root=staged.cache_root,
        build_root=staged.build_root,
        publish=_fail_if_called,
    )

    profile = ModelProfile.model_validate_json(_proposal(staged).read_text(encoding="utf-8"))
    assert profile.fingerprint.digest == model_fingerprint_digest(_description())
    assert not staged.cache_root.exists()


def _vendor_model_proc(staged: SimpleNamespace, content: bytes) -> str:
    path = staged.profiles / "model-proc" / "example.json"
    path.parent.mkdir()
    path.write_bytes(content)
    return "model-proc/example.json"


def test_a_first_proposal_carries_the_drafts_inference_decisions_and_vendored_model_proc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Decisions a human wrote in the recipe, so the proposal needs no hand edit to say them."""
    staged = _staged(tmp_path, monkeypatch)
    model_proc = b'{"json_schema_version": "2.2.0"}'
    draft = _recipe_document()["draft"] | {  # type: ignore[operator]
        "role": "text_recognition",
        "preprocessing_backend": "ie",
        "precision_hint": "f32",
        "model_proc": _vendor_model_proc(staged, model_proc),
    }

    preparation.prepare(
        AcquisitionRecipe.model_validate(_recipe_document(draft=draft)),
        cache_root=staged.cache_root,
        build_root=staged.build_root,
        publish=_fail_if_called,
    )

    profile = ModelProfile.model_validate_json(_proposal(staged).read_text(encoding="utf-8"))
    assert profile.inference.preprocessing_backend == "ie"
    assert profile.inference.precision_hint == "f32"
    assert profile.model_proc is not None
    assert profile.model_proc.path == "model-proc/example.json"
    assert profile.model_proc.sha256 == hashlib.sha256(model_proc).hexdigest()


def test_a_draft_naming_a_model_proc_that_is_not_vendored_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = _staged(tmp_path, monkeypatch)
    draft = _recipe_document()["draft"] | {"model_proc": "model-proc/absent.json"}  # type: ignore[operator]

    with pytest.raises(RuntimeError, match="model_proc"):
        preparation.prepare(
            AcquisitionRecipe.model_validate(_recipe_document(draft=draft)),
            cache_root=staged.cache_root,
            build_root=staged.build_root,
            publish=_fail_if_called,
        )
    assert not _proposal(staged).exists()


def test_a_divergence_proposal_keeps_the_committed_model_proc_and_inference_decisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A successor proposed against a committed document says everything the document decided.

    Dropping its model-proc would draft a recogniser with no alphabet and no input normalisation,
    and the only cue would be one missing block in a JSON diff.
    """
    staged = _staged(tmp_path, monkeypatch)
    model_proc = b'{"json_schema_version": "2.2.0"}'
    committed = _profile_document(fingerprint_digest="0" * 64)
    committed["model_proc"] = {
        "path": _vendor_model_proc(staged, model_proc),
        "sha256": hashlib.sha256(model_proc).hexdigest(),
    }
    committed["role"] = "text_recognition"
    committed["inference"] = committed["inference"] | {"precision_hint": "f32", "threshold": None}  # type: ignore[operator]
    _commit(staged, committed)

    preparation.prepare(
        staged.recipe,
        cache_root=staged.cache_root,
        build_root=staged.build_root,
        publish=_fail_if_called,
    )

    profile = ModelProfile.model_validate_json(_proposal(staged, version=2).read_text(encoding="utf-8"))
    assert profile.model_proc is not None
    assert profile.model_proc.model_dump() == committed["model_proc"]
    assert profile.inference.precision_hint == "f32"


def test_a_successor_that_cannot_keep_the_committed_model_proc_prints_why_and_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dynamic export cannot carry the model-proc its committed document names.

    The divergence is the evidence a human needs to decide what the successor is, so it is printed
    before the refusal rather than lost behind a validation error, and nothing is proposed.
    """
    dynamic = ModelDescription(
        model_info={"labels": "cat dog", "model_type": "YOLO"},
        inputs=[_port("[?,3,?,?]")],
        outputs=[_port("[1,84,8400]")],
    )
    staged = _staged(tmp_path, monkeypatch, described=dynamic)
    model_proc = b'{"json_schema_version": "2.2.0"}'
    committed = _profile_document(fingerprint_digest="0" * 64)
    committed["model_proc"] = {
        "path": _vendor_model_proc(staged, model_proc),
        "sha256": hashlib.sha256(model_proc).hexdigest(),
    }
    _commit(staged, committed)

    with pytest.raises(RuntimeError, match="model-proc"):
        preparation.prepare(
            staged.recipe,
            cache_root=staged.cache_root,
            build_root=staged.build_root,
            publish=_fail_if_called,
        )

    assert "diverges: fingerprint.digest" in capsys.readouterr().out
    assert not _proposal(staged, version=2).exists()


def test_the_paddle_dictionary_reader_takes_plain_and_quoted_entries_in_order(tmp_path: Path) -> None:
    path = tmp_path / "inference.yml"
    path.write_text(
        "PreProcess:\n  - DecodeImage\nPostProcess:\n  name: CTCLabelDecode\n  character_dict:\n"
        "  - 0\n  - 'a'\n  - ''''\n  - '-'\n\n",
        encoding="utf-8",
    )

    assert character_dict(str(path)) == ["0", "a", "'", "-"]


@pytest.mark.parametrize("entry", ['  - "0"', "  - ~", "  -", "    nested: 1", "  - 'open"])
def test_the_paddle_dictionary_reader_refuses_a_format_it_does_not_know(tmp_path: Path, entry: str) -> None:
    """A dictionary read wrongly shifts every gathered column, so it fails rather than guessing."""
    path = tmp_path / "inference.yml"
    path.write_text(f"PostProcess:\n  character_dict:\n  - 1\n{entry}\n", encoding="utf-8")

    with pytest.raises(ValueError):
        character_dict(str(path))


@pytest.mark.security
def test_the_digits_recipe_fetches_paddlepaddles_onnx_at_one_commit() -> None:
    """The committed route: the publisher's own files, by commit and by hash."""
    recipe = recipe_catalog.load_recipes()["text-recognition-digits-v1"]
    commit = "ed152b8b495f84de93cda5709d768548a9127622"

    assert recipe.engine == "fetch_then_derive"
    assert [spec.name for spec in recipe.inputs] == ["inference.onnx", "inference.yml"]
    for spec in recipe.inputs:
        assert spec.url == (
            f"https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_onnx/resolve/{commit}/{spec.name}"
        )
    assert recipe.derivation is not None
    assert recipe.derivation.script == "make_digit_model.py"
    assert recipe.draft is not None
    assert (recipe.draft.precision_hint, recipe.draft.preprocessing_backend) == ("f32", "ie")
    # Not in a bundle: the profile is a proposal until its owner commits the document.
    assert recipe.bundles == []


@pytest.mark.security
def test_the_export_container_binds_the_build_root_and_never_the_model_cache(
    tmp_path: Path,
) -> None:
    # `.models` is mounted read-only into every integration run, is walked by `--verify-only`, and
    # has an explicit mode policy, while the download scripts build and tear down multi-gigabyte
    # virtual environments under `$HOME`. So the export writes to an ignored build root instead.
    recipe = AcquisitionRecipe.model_validate(_recipe_document())

    command = containers.docker_export_command(recipe, tmp_path / "build", "pinned-image", identity="0:0")

    mounts = [value for flag, value in zip(command, command[1:]) if flag == "--volume"]
    assert mounts == [
        f"{tmp_path / 'build' / 'models'}:/build-models",
        f"{tmp_path / 'build' / 'home'}:/build-home",
    ]
    assert "HOME=/build-home" in command
    assert "MODELS_PATH=/build-models" in command
    assert command[-4:] == ["--model", "example@v1", "--outdir", "/build-models"]
    assert command[-5].startswith("/opt/intel/dlstreamer/scripts/download_models/")
    assert "--network" not in command


@pytest.mark.security
def test_the_printed_export_command_hides_proxy_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """The export command is printed before it runs, and a forwarded proxy URL may carry a password."""
    # Assembled at run time so the source holds no URL with credentials in it (secret scanners flag one).
    credentials = ":".join(("alice", "s3cr%40t"))
    proxy = f"http://{credentials}@proxy.example:911"
    monkeypatch.setenv("https_proxy", proxy)
    monkeypatch.setenv("no_proxy", "localhost,127.0.0.1")
    command = ["docker", "run", *containers.forwarded_proxy_arguments(), "image"]

    printed = containers.printable_command(command)

    assert "alice" not in printed and "s3cr" not in printed
    assert "https_proxy=http://***@proxy.example:911" in printed
    assert "no_proxy=localhost,127.0.0.1" in printed
    assert f"https_proxy={proxy}" in command


def _flag_values(command: list[str], flag: str) -> list[str]:
    return [value for name, value in zip(command, command[1:]) if name == flag]


def test_the_container_identity_inverts_with_the_daemons_user_namespace() -> None:
    """`--user $(id -u):$(id -g)` is not a portable way to say "write these files as me".

    Measured on a rootless host, whose user namespace maps host uid 1000 to container 0: both the
    image's default user and `--user 1000:1000` land on host subuid 100999 and fail to write the bound
    build root — `[Errno 13] Permission denied: '/build-home/.virtualenvs'` — while `--user 0:0`
    writes files the invoking user owns, which is what the host-side verify and publish phases need.
    Under a rootful daemon the mapping is the identity, so the two answers swap: `0:0` would leave
    root-owned scratch in the operator's tree and the caller's own uid is what lands as the caller.

    So the value inverts with the daemon's mode, and this is the decision that reads it. Both branches
    are asserted here because only one of them can be executed on any single host.
    """
    rootless = identity.container_identity_argument(rootless=True, override=None, uid=1000, gid=1000)
    rootful = identity.container_identity_argument(rootless=False, override=None, uid=1000, gid=1000)

    assert (rootless, rootful) == ("0:0", "1000:1000")


@pytest.mark.parametrize("rootless", [True, False, None])
def test_an_explicit_run_as_wins_over_whatever_the_daemon_reports(rootless: bool | None) -> None:
    """`RUN_AS` is the escape hatch for an environment detection cannot read.

    A remote daemon, Docker-in-Docker, and a userns-remapped rootful daemon all defeat the mode
    signal, so an operator has to be able to say the answer outright — including in the case where
    nothing could be detected at all, which is the case they are most likely to be in.
    """
    assert identity.container_identity_argument(rootless=rootless, override="4:7", uid=1000, gid=1000) == "4:7"


def test_an_undetectable_daemon_mode_refuses_rather_than_guessing() -> None:
    """Guessing writes files the operator may be unable to delete, so neither answer is safe.

    Under a rootless daemon the wrong guess cannot write the build root at all; under a rootful one it
    leaves root-owned scratch behind. The refusal names the variable that resolves it.
    """
    with pytest.raises(RuntimeError, match="RUN_AS"):
        identity.container_identity_argument(rootless=None, override=None, uid=1000, gid=1000)


@pytest.mark.parametrize(
    ("returncode", "stdout", "expected"),
    [
        (0, "name=seccomp,profile=builtin\nname=rootless\nname=cgroupns\n", True),
        (0, "name=seccomp,profile=builtin\nname=cgroupns\n", False),
        (0, "name=rootlessish\n", False),
        (0, "\n", None),
        (1, "", None),
    ],
)
def test_the_daemon_mode_is_read_from_the_daemons_own_security_options(
    monkeypatch: pytest.MonkeyPatch, returncode: int, stdout: str, expected: bool | None
) -> None:
    """`SecurityOptions` is the daemon's answer; the client context is a caller-chosen label.

    `.ClientInfo.Context` would be easier to read and is not evidence — a rootful context can be named
    `rootless`. An unreadable or empty answer is reported as unknown rather than as "not rootless", so
    the decision above can refuse instead of inheriting a guess from a failed query.
    """
    recorded: list[list[str]] = []

    def _docker_info(command: list[str], **keywords: object) -> subprocess.CompletedProcess[str]:
        recorded.append(list(command))
        return subprocess.CompletedProcess(command, returncode, stdout=stdout, stderr="")

    monkeypatch.setattr(identity.subprocess, "run", _docker_info)

    assert identity.daemon_is_rootless() is expected
    assert recorded == [["docker", "info", "--format", identity.SECURITY_OPTIONS_FORMAT]]
    assert "{{range .SecurityOptions}}" in identity.SECURITY_OPTIONS_FORMAT


def test_both_container_phases_run_as_the_identity_they_are_given(tmp_path: Path) -> None:
    # One decision, two containers: the describe phase reads what the export phase wrote, so a remap
    # that decided who owns the candidate bytes has to decide who can read them too.
    recipe = AcquisitionRecipe.model_validate(_recipe_document())

    export = containers.docker_export_command(recipe, tmp_path, "pinned-image", identity="0:0")
    describe = containers.docker_describe_command(tmp_path / "FP32" / "example.xml", "pinned-image", identity="0:0")

    assert _flag_values(export, "--user") == ["0:0"]
    assert _flag_values(describe, "--user") == ["0:0"]


def test_the_identity_reader_prefers_an_override_over_asking_the_daemon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `RUN_AS` short-circuits the query rather than being compared with its answer: an operator whose
    # daemon cannot be asked at all still has to be able to start both containers.
    monkeypatch.setenv("RUN_AS", "0:0")
    monkeypatch.setattr(
        identity.subprocess,
        "run",
        lambda *arguments, **keywords: pytest.fail("the daemon was asked despite RUN_AS"),
    )

    assert identity.container_identity() == "0:0"

    monkeypatch.delenv("RUN_AS")
    monkeypatch.setattr(identity, "daemon_is_rootless", lambda: False)

    assert identity.container_identity() == f"{os.getuid()}:{pwd.getpwuid(os.getuid()).pw_gid}"


def test_the_rootful_gid_is_the_login_group_not_the_shell_s_current_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """The installer re-runs itself under `sg docker`, making the docker group current; a later login shell's is the
    login group. Taking the current one would change the containers' group from run to run."""
    monkeypatch.delenv("RUN_AS", raising=False)
    monkeypatch.setattr(identity, "daemon_is_rootless", lambda: False)
    monkeypatch.setattr(identity.os, "getgid", lambda: 988)

    assert identity.container_identity() == f"{os.getuid()}:{pwd.getpwuid(os.getuid()).pw_gid}"


def test_the_command_line_front_prints_the_identity_and_fails_loudly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`make serve-http` builds its own `docker run`, so it reads the decision through this.

    A recipe substituting a command cannot tell an empty answer from a failed one, so a refusal must
    never reach stdout: it would become `--user ""`, or a container silently started at the image's own
    uid — the defect this whole decision exists to remove.
    """
    monkeypatch.delenv("RUN_AS", raising=False)
    monkeypatch.setattr(identity, "daemon_is_rootless", lambda: True)

    assert identity.main() == 0
    assert capsys.readouterr().out == "0:0\n"

    monkeypatch.setattr(identity, "daemon_is_rootless", lambda: None)

    assert identity.main() == 2
    printed = capsys.readouterr()
    assert printed.out == ""
    assert "RUN_AS" in printed.err


def _makefile_define(name: str) -> list[str]:
    """The body of one `define NAME ... endef` block."""
    lines = (REPOSITORY_ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith(f"define {name}"))
    end = next(index for index, line in enumerate(lines[start:], start) if line == "endef")
    return lines[start + 1 : end]


def _makefile_recipe(name: str) -> list[str]:
    """The recipe lines of one target, with any `$(call <define>,...)` resolved to its body.

    A recipe that is nothing but one `$(call)` is where this parser used to go blind: it returned the
    single call line, so a check reading the recipe for a flag found nothing and — worse — a check
    looping over its lines looking for one asserted nothing at all while still passing. Two targets
    now share `serve_http_container`, which is exactly the shape that shares a rule between call
    sites, so the parser has to see through one level of it.
    """
    lines = (REPOSITORY_ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith(f"{name}:"))
    recipe: list[str] = []
    for line in lines[start + 1 :]:
        if not line.startswith("\t"):
            break
        called = re.search(r"\$\(call ([a-z_]+)", line)
        recipe.extend(_makefile_define(called.group(1)) if called else [line])
    return recipe


def _serve_http_targets() -> list[str]:
    """Every target that publishes this server over HTTP, discovered rather than listed.

    A hand-maintained tuple was a second place to remember, and it went wrong: it missed
    `serve-example-http` when that target was added, leaving the one route a consumer outside this
    repository has to `detect_video_events` outside the invariant below.

    Discovery keys on `--publish` in the *resolved* recipe, which is what "publishes this server over
    HTTP" actually means — deliberately not on the shared `$(call serve_http_container,...)`, though
    every such target routes through it today. Keying on the call would re-open the hole from the other
    side: a target that stops using the macro and inlines its own `docker run` would vanish from the
    list and take its own invariant with it, silently, which is precisely the edit this test exists to
    survive. Any target that serves HTTP has to publish a port; none that does anything else does.

    The next target added is then covered without editing this file.
    """
    lines = (REPOSITORY_ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
    return [
        name
        for name in (line.split(":", 1)[0] for line in lines if re.match(r"^[a-zA-Z0-9_-]+:", line))
        if any("--publish" in entry for entry in _makefile_recipe(name))
    ]


def test_every_container_the_makefile_starts_takes_its_user_from_the_one_decision() -> None:
    """Two call sites of one rule is where a later edit fixes one and leaves the other.

    `serve-http` and the `prepare-models` export need the same `--user` value for the same reason, and
    reached it by different routes for a while: a documented `RUN_AS=0:0` step on one and nothing on
    the other. So this asserts the route rather than the value — the Makefile may not hard-code an
    identity, and every `--user` it passes has to come from `acquisition.identity`, which is also the
    only module in the package allowed to decide one.
    """
    makefile = (REPOSITORY_ROOT / "Makefile").read_text(encoding="utf-8")
    words = makefile.split()
    passed = [value for flag, value in zip(words, words[1:]) if flag == "--user"]
    # Every value, not a count of them: the invariant is that no `--user` in this file names an
    # identity of its own, and a second legitimate call site is a normal thing to add — a target that
    # removes published files needs the same value as `serve-http`, because unlinking a published file
    # needs write on the directory its publisher owns. Pinning the number instead would measure how many
    # targets happen to exist and would fail on exactly the edit that keeps the rule.
    # `prepare-models` passes none: it goes through the package, which reads the same decision.
    assert passed, "no --user is passed anywhere, so this invariant has stopped being checked"
    assert set(passed) == {'"$$user"'}, passed

    # Every target that publishes this server over HTTP, not only the production one: a profile-
    # installing composition root is the sole route to `detect_video_events`, and a second call site of
    # one rule is where a later edit fixes one and leaves the other. Discovered rather than listed, so
    # this covers whichever of them the tree in hand actually defines.
    serve_targets = _serve_http_targets()
    assert "serve-http" in serve_targets, serve_targets
    for target in serve_targets:
        recipe = _makefile_recipe(target)
        # The loop below asserts nothing when the recipe is empty, and a recipe reduced to one
        # unresolved `$(call)` is empty as far as this parser is concerned. So the count is asserted
        # first, or the invariant it guards passes vacuously.
        assert len(recipe) > 5, (target, recipe)
        assert any("-m acquisition.identity" in line for line in recipe), (target, recipe)
        # The staging tmpfs is mode 0700 and the process that writes it is the one `--user` names, so
        # its owner is derived from the same value rather than pinned to the image's uid.
        derived = 0
        for line in recipe:
            for assignment in ("uid=", "gid="):
                if assignment in line:
                    assert f"{assignment}$${{user" in line, line
                    derived += 1
        assert derived == 2, (target, derived)

    package = REPOSITORY_ROOT / "acquisition"
    deciding = {
        path.name for path in package.glob("*.py") if "ROOTLESS_SECURITY_OPTION" in path.read_text(encoding="utf-8")
    }
    assert deciding == {"identity.py"}, deciding
    assert "from acquisition.identity import container_identity" in (
        (package / "containers.py").read_text(encoding="utf-8")
    )


def test_the_export_container_forwards_the_hosts_proxy_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A container inherits nothing from a daemon configured with a proxy.

    Measured: with no proxy in the container the samples wrapper's `pip` dies with `[Errno 101]
    Network is unreachable` before any model is exported. Only the names the invoking environment
    actually sets are forwarded, so an unset one is never turned into an empty value the tools inside
    would then honour as "no proxy".
    """
    recipe = AcquisitionRecipe.model_validate(_recipe_document())
    for name in ("http_proxy", "https_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("https_proxy", "http://proxy.invalid:912")
    monkeypatch.setenv("NO_PROXY", "localhost")

    forwarded = _flag_values(
        containers.docker_export_command(recipe, tmp_path, "pinned-image", identity="0:0"),
        "--env",
    )

    assert "https_proxy=http://proxy.invalid:912" in forwarded
    assert "NO_PROXY=localhost" in forwarded
    assert [value for value in forwarded if value.startswith("http_proxy")] == []
    assert [value for value in forwarded if value.startswith("no_proxy")] == []


@pytest.mark.security
def test_the_fingerprint_container_runs_with_networking_disabled(tmp_path: Path) -> None:
    # Phase two reads what phase one produced. It needs no network, and saying so is what keeps the
    # fingerprint a measurement of local bytes.
    command = containers.docker_describe_command(tmp_path / "FP32" / "example.xml", "pinned-image", identity="0:0")

    assert command[:5] == ["docker", "run", "--rm", "--network", "none"]
    assert f"{tmp_path / 'FP32'}:/candidate:ro" in command
    assert command[-1] == "/candidate/example.xml"


class _RecordingRunner:
    """A `subprocess.run` that records every argv and fails the container it is told to.

    It answers `docker info` as a rootless daemon, because the export phase asks which `--user` value
    this host needs before it starts anything. Any other reply would refuse before the container it is
    here to observe existed.
    """

    def __init__(self, *, time_out: bool) -> None:
        self.commands: list[list[str]] = []
        self._time_out = time_out

    def __call__(self, command: list[str], **keywords: object) -> subprocess.CompletedProcess[str]:
        self.commands.append(list(command))
        if command[:2] == ["docker", "info"]:
            return subprocess.CompletedProcess(command, 0, stdout="name=rootless\n", stderr="")
        if self._time_out and command[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(command, 1)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")


@pytest.mark.parametrize("time_out", [False, True])
def test_a_named_export_container_is_force_removed_even_when_the_client_is_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, time_out: bool
) -> None:
    """`--rm` alone does not survive a timeout, and the container it leaves has the network.

    A `subprocess` timeout SIGKILLs the `docker` *client*; the container keeps running with the build
    root still bound and `--rm` fires only when it exits on its own. So a re-run has two writers in
    one directory and `candidate_files`' "exactly one `.xml`" reads a half-written pair. The Makefile
    already learned this for its containerised pytest layers — a name, a leading force-remove, and a
    trap that removes on every exit path — and this is the same fix, so both bracketing removals are
    asserted rather than only the tidy one.
    """
    recipe = AcquisitionRecipe.model_validate(_recipe_document())
    runner = _RecordingRunner(time_out=time_out)
    monkeypatch.setattr(containers.subprocess, "run", runner)
    monkeypatch.setattr(
        containers,
        "pinned_compatibility",
        lambda: ModelCompatibility(image="pinned-image", gstreamer="1.28.2", dl_streamer="2026.2.0"),
    )
    name = containers.export_container_name(recipe)
    assert _flag_values(
        containers.docker_export_command(recipe, tmp_path, "pinned-image", identity="0:0"),
        "--name",
    ) == [name]

    if time_out:
        with pytest.raises(subprocess.TimeoutExpired):
            containers.export_candidate(recipe, tmp_path / "build")
    else:
        # The export "succeeds" and produces nothing, which is a different refusal; the removals
        # around it are the claim, and they have to hold on both paths.
        with pytest.raises(RuntimeError, match="produced no"):
            containers.export_candidate(recipe, tmp_path / "build")

    removal = ["docker", "rm", "--force", name]
    # The daemon-mode query comes first and starts nothing; the bracketing is what follows it.
    identity_query, *bracketed = runner.commands
    assert identity_query[:2] == ["docker", "info"], runner.commands
    assert bracketed[0] == removal, runner.commands
    assert bracketed[-1] == removal, runner.commands


def test_the_model_description_program_reports_rt_info_and_every_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The program the fingerprint container runs, exercised against a stub OpenVINO.

    It travels as a program rather than as an import because the pinned image ships OpenVINO and no
    pydantic, so the container cannot import this repository's contracts. That makes it invisible to
    the linter, which is why its behaviour is pinned here and its output validated on the host.
    """

    class _Port:
        def __init__(self, name: str | None, shape: str) -> None:
            self._name = name
            self._shape = shape

        def get_any_name(self) -> str:
            if self._name is None:
                raise RuntimeError("Attempt to get a name for a Tensor without names")
            return self._name

        def get_partial_shape(self) -> str:
            return self._shape

        def get_element_type(self) -> object:
            return SimpleNamespace(get_type_name=lambda: "f32")

    model = SimpleNamespace(
        has_rt_info=lambda keys: keys == ["model_info"],
        get_rt_info=lambda keys: SimpleNamespace(value={"labels": "cat dog", "nested": {"threshold": 0.7}}),
        inputs=[_Port("images", "[?,3,?,?]")],
        outputs=[_Port(None, "[1,84,8400]")],
    )
    monkeypatch.setitem(
        sys.modules,
        "openvino",
        SimpleNamespace(Core=lambda: SimpleNamespace(read_model=lambda path: model)),
    )
    namespace: dict[str, object] = {"__name__": "describe_program_under_test"}
    # The program text shipped into the image, run here against the stubbed openvino above.
    # pylint: disable-next=exec-used
    exec(compile(descriptions.DESCRIBE_PROGRAM, "<describe-program>", "exec"), namespace)

    described = namespace["describe"]("/candidate/example.xml")  # type: ignore[operator]

    assert described == {
        "model_info": {"labels": "cat dog", "nested/threshold": "0.7"},
        "inputs": [{"name": "images", "partial_shape": "[?,3,?,?]", "element_type": "f32"}],
        "outputs": [{"name": "output:0", "partial_shape": "[1,84,8400]", "element_type": "f32"}],
    }
    # And the host's own contract accepts it, which is the only reason the program's shape matters.
    assert model_fingerprint_digest(ModelDescription.model_validate(described))


def test_the_description_program_reports_a_derivations_provenance_only_where_it_is_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A derived network's head is decided by `rt_info/derivation`, not by `model_info`.

    The digits IR gathers 11 of 18,385 columns. Which ones, and from which source files, is recorded
    under `rt_info/derivation`, and a fingerprint that missed it would not move if a different
    dictionary picked different columns. Absent, the key is left out entirely, so no network that
    carries none, which is every committed profile, describes or digests differently.
    """
    subtrees = {
        "model_info": {},
        "derivation": {"gather_columns": "0,1,2", "source_onnx_sha256": "a" * 64},
    }
    port = SimpleNamespace(
        get_any_name=lambda: "x",
        get_partial_shape=lambda: "[1,3,48,320]",
        get_element_type=lambda: SimpleNamespace(get_type_name=lambda: "f32"),
    )
    model = SimpleNamespace(
        has_rt_info=lambda keys: keys[0] in subtrees,
        get_rt_info=lambda keys: SimpleNamespace(value=subtrees[keys[0]]),
        inputs=[port],
        outputs=[port],
    )
    monkeypatch.setitem(
        sys.modules,
        "openvino",
        SimpleNamespace(Core=lambda: SimpleNamespace(read_model=lambda path: model)),
    )
    namespace: dict[str, object] = {"__name__": "describe_program_under_test"}
    # The program text shipped into the image, run here against the stubbed openvino above.
    # pylint: disable-next=exec-used
    exec(compile(descriptions.DESCRIBE_PROGRAM, "<describe-program>", "exec"), namespace)

    described = ModelDescription.model_validate(namespace["describe"]("/candidate/x.xml"))  # type: ignore[operator]

    assert described.derivation == {"gather_columns": "0,1,2", "source_onnx_sha256": "a" * 64}
    other_columns = described.model_copy(update={"derivation": described.derivation | {"gather_columns": "0,1,3"}})
    assert model_fingerprint_digest(other_columns) != model_fingerprint_digest(described)
    without = described.model_copy(update={"derivation": {}})
    assert "derivation" not in without.fingerprinted()
    assert "derivation" in described.fingerprinted()


def test_the_derivation_writes_its_provenance_under_the_key_the_description_reads() -> None:
    program = (REPOSITORY_ROOT / "acquisition" / "in_image" / "make_digit_model.py").read_text(encoding="utf-8")

    assert f'DERIVATION_RT_INFO = "{descriptions.DERIVATION_RT_INFO}"' in program


def test_the_default_bundle_selects_the_committed_generalist_recipes() -> None:
    selected = [recipe.profile_id for recipe in recipe_catalog.select_recipes("default")]

    assert sorted(selected) == ["person-reid-v1", "text-detection-v1", "text-recognition-v1"]


def test_the_default_bundle_installs_no_agpl_model() -> None:
    """The installer prepares the default bundle on every install, so it holds no copyleft model.

    The Ultralytics YOLO models are AGPL-3.0 and are installed only on request, from their own bundle.
    """
    profiles = profile_contract.profiles_directory()
    licenses = {
        recipe.profile_id: json.loads((profiles / f"{recipe.profile_id}.json").read_text(encoding="utf-8"))["source"][
            "license"
        ]
        for recipe in recipe_catalog.select_recipes("default")
    }

    assert not [profile for profile, license in licenses.items() if "GPL" in license], licenses
    assert {recipe.profile_id for recipe in recipe_catalog.select_recipes("ultralytics")} == {
        "coco-detection-v1",
        "person-pose-v1",
    }


def test_the_default_and_ultralytics_bundles_install_every_profile_a_container_suite_requires() -> None:
    """`make prepare-models MODELS=default,ultralytics` has to leave `make test-integration` runnable.

    `required_by` makes a missing prerequisite loud in `verify-models`; this makes the documented
    command for the container suites enough.
    """
    selected = {recipe.profile_id for recipe in recipe_catalog.select_recipes("default,ultralytics")}

    assert set(recipe_catalog.required_profiles()) <= selected


def test_skip_installed_prepares_only_the_profiles_not_installed_yet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The installer's re-runs: an installed profile is left alone instead of being exported again."""
    prepared: list[str] = []
    monkeypatch.setattr(prepare_script, "installed_profile_ids", lambda _root: {"text-detection-v1"})
    monkeypatch.setattr(prepare_script, "prepare", lambda recipe, **_: prepared.append(recipe.profile_id))

    main(["--output-root", str(tmp_path), "--skip-installed"])

    assert sorted(prepared) == ["person-reid-v1", "text-recognition-v1"]
    assert "already installed text-detection-v1" in capsys.readouterr().out


def test_without_skip_installed_every_selected_profile_is_prepared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`make prepare-models` keeps re-running every profile, which is how it notices a toolchain that moved."""
    prepared: list[str] = []
    monkeypatch.setattr(prepare_script, "installed_profile_ids", lambda _root: {"text-detection-v1"})
    monkeypatch.setattr(prepare_script, "prepare", lambda recipe, **_: prepared.append(recipe.profile_id))

    main(["--output-root", str(tmp_path)])

    assert sorted(prepared) == ["person-reid-v1", "text-detection-v1", "text-recognition-v1"]


def test_skip_installed_is_refused_beside_verify_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as failure:
        main(["--output-root", str(tmp_path), "--verify-only", "--skip-installed"])

    assert failure.value.code == 2
    assert "--skip-installed" in capsys.readouterr().err


def test_installed_profile_ids_finds_an_installed_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / f"{PROFILE_ID}.json").write_text(
        json.dumps(_profile_document(fingerprint_digest="0" * 64)), encoding="utf-8"
    )
    monkeypatch.setattr(profile_contract, "profiles_directory", lambda: profiles)
    _declare_recipes(tmp_path, monkeypatch)

    assert verification.installed_profile_ids(_install_example(tmp_path)) == {PROFILE_ID}
    assert verification.installed_profile_ids(tmp_path / "empty") == set()


def test_installed_profile_ids_names_the_directory_to_remove_when_the_cache_holds_another_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The installer's re-run meets a bumped profile here, so it needs the same remedy verification gives."""
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    bumped = _profile_document(fingerprint_digest="0" * 64)
    files = bumped["files"]
    assert isinstance(files, list)
    files[0] |= {"size_bytes": len(NETWORK_BYTES) + 20}
    (profiles / f"{PROFILE_ID}.json").write_text(json.dumps(bumped), encoding="utf-8")
    monkeypatch.setattr(profile_contract, "profiles_directory", lambda: profiles)
    _declare_recipes(tmp_path, monkeypatch)
    cache_root = _install_example(tmp_path)

    with pytest.raises(RuntimeError) as failure:
        verification.installed_profile_ids(cache_root)

    assert str(cache_root / PROFILE_ID) in str(failure.value)
    assert "remove" in str(failure.value)


def test_a_named_profile_and_a_named_bundle_both_select() -> None:
    """Two kinds of name in one argument, and only the identifier resolves to a single profile."""
    assert [recipe.profile_id for recipe in recipe_catalog.select_recipes("coco-detection-v1")] == ["coco-detection-v1"]
    assert len(recipe_catalog.select_recipes("default")) > 1


def test_an_unknown_selection_is_refused_rather_than_silently_installing_nothing() -> None:
    with pytest.raises(RuntimeError, match="yolo26s-seg"):
        recipe_catalog.select_recipes("yolo26s-seg")


def test_every_engine_the_recipe_contract_offers_is_one_preparation_can_run() -> None:
    """An engine nobody dispatches on is a claim the catalog cannot honour.

    `dlstreamer_hf` sat in this enumeration with no recipe, no branch and no document: the
    interpreter is chosen from the script's own `.py` suffix rather than from the engine, so the
    literal selected nothing and a recipe naming it would have been exported by the samples path
    regardless. A closed enumeration is only meaningful where every member means something.
    """
    engines = set(get_args(get_type_hints(AcquisitionRecipe)["engine"]))

    assert engines == {"direct", "dlstreamer_samples", "fetch_then_derive"}


def test_every_committed_recipe_can_be_acquired_by_the_engine_it_names() -> None:
    """The catalog honesty check: a recipe may not claim a capability it does not have.

    A `direct` recipe is only meaningful with a committed document carrying an allowlisted HTTPS
    origin per file — that is the one pin class with the strong property, and losing it silently
    would be the regression this test exists to prevent. A container recipe instead needs to declare
    where its export lands.

    It does **not** need a draft. That half was asserted here and it enshrined the code against the
    contract's own prose: a draft carries what no measurement can supply *and no committed document
    yet does*, so a promoted profile's recipe may drop it. The draft is required exactly where it is
    the only source, which `test_a_first_proposal_still_needs_the_draft_no_document_can_supply`
    covers.
    """
    recipes = recipe_catalog.load_recipes()

    assert recipes
    for recipe in recipes.values():
        if recipe.engine == "fetch_then_derive":
            # The inputs carry the direct engine's guarantee; the network is built here from them, so
            # a document for it may never claim the content pin its own bytes do not have.
            for spec in recipe.inputs:
                assert spec.url.startswith("https://"), recipe.profile_id
                assert spec.url.split("/")[2] in ALLOWED_HOSTS, recipe.profile_id
            assert recipe.draft is None or recipe.draft.pin != "content_hash", recipe.profile_id
            continue
        if recipe.engine != "direct":
            assert recipe.produces is not None, recipe.profile_id
            continue
        document = profile_contract.profiles_directory() / f"{recipe.profile_id}.json"
        committed = json.loads(document.read_text(encoding="utf-8"))
        assert committed["pin"] == "content_hash", recipe.profile_id
        for file_spec in committed["files"]:
            assert file_spec["url"].startswith("https://"), recipe.profile_id
            host = file_spec["url"].split("/")[2]
            assert host in ALLOWED_HOSTS, recipe.profile_id


def test_a_derived_companion_is_declared_by_the_recipe_and_recorded_by_the_document() -> None:
    """The two halves of a companion file have to agree, in both directions.

    Both mismatches were measured while this landed, and neither is loud in the right place:

    - derived but not recorded → every run reports `metadata is not recorded in the committed
      profile`, publishes nothing and installs nothing. That is propose-never-overwrite working
      exactly as designed, on a catalog that can never converge;
    - recorded but not derived → admission refuses the whole set with "sources must contain each
      admitted asset", because publication is all-or-nothing over the recorded files.

    A recipe with no committed document yet is **not** either of those: it is the required
    intermediate state of the propose-then-promote workflow, so it is skipped rather than read — the
    unconditional read is what made committing a recipe before its document redden this gate with a
    `FileNotFoundError` from an unrelated suite.
    """
    recipes = recipe_catalog.load_recipes()
    checked = 0

    assert recipes
    for recipe in recipes.values():
        document = profile_contract.profiles_directory() / f"{recipe.profile_id}.json"
        if not document.is_file():
            assert recipe.draft is not None, recipe.profile_id
            continue
        checked += 1
        recorded = {file_spec["role"] for file_spec in json.loads(document.read_text(encoding="utf-8"))["files"]}
        assert ("metadata" in recorded) == (recipe.derives is not None), recipe.profile_id
    # So the skip above can never make this check vacuous.
    assert checked, "no committed recipe has a promoted document; the pairing is unchecked"


def test_every_profile_a_recipe_declares_required_names_a_suite_that_resolves_it() -> None:
    """The declared coupling has to be real, or the hard failure it causes is superstition.

    Each path a recipe names must exist and must mention the profile identifier, so moving or renaming
    the suite that depends on a profile fails here instead of leaving `verify-models` insisting on a
    profile nothing resolves any more.

    Only the paths. The other half of this check demanded a committed document per required profile,
    which the propose-then-promote workflow's own intermediate state legitimately lacks — and
    `test_verify_only_names_promotion_for_a_required_recipe_with_no_committed_document` is where that
    state belongs. The path half needed no such relaxation.
    """
    required = recipe_catalog.required_profiles()

    assert required
    for profile_id, suites in required.items():
        assert suites, profile_id
        for suite in suites:
            path = REPOSITORY_ROOT / suite
            assert path.is_file(), suite
            assert profile_id in path.read_text(encoding="utf-8"), suite


def test_a_draft_kept_beside_a_committed_document_agrees_with_it() -> None:
    """Every draft field is one the promoted document also owns, so a kept copy has to stay equal.

    The document is the authority — acquisition reads these from it wherever it exists, which is what
    lets a recipe drop its draft altogether — so a drift here changes nothing at acquisition time and
    would sit in the catalog stating something false. Two of the fields used to be worse than
    decorative: `layout` decides which reported dimension is the width, and a drifted `color_order`
    once produced a profile that could not link at all.
    """
    checked = 0

    for recipe in recipe_catalog.load_recipes().values():
        document = profile_contract.profiles_directory() / f"{recipe.profile_id}.json"
        if recipe.draft is None or not document.is_file():
            continue
        committed = ModelProfile.model_validate_json(document.read_text(encoding="utf-8"))
        draft = recipe.draft
        checked += 1
        assert (draft.role, draft.model_family, draft.precision, draft.pin) == (
            committed.role,
            committed.model_family,
            committed.precision,
            committed.pin,
        ), recipe.profile_id
        assert (draft.layout, draft.color_order) == (
            committed.input.layout,
            committed.input.color_order,
        ), recipe.profile_id
        assert draft.upstream.model_dump() == committed.source.model_dump(), recipe.profile_id
        # The three optional decisions are compared only where the draft states one: absent, it
        # drafts the old default and claims nothing about the document a human then edited.
        promoted = {
            "preprocessing_backend": committed.inference.preprocessing_backend,
            "precision_hint": committed.inference.precision_hint,
            "model_proc": None if committed.model_proc is None else committed.model_proc.path,
        }
        for field, value in promoted.items():
            declared = getattr(draft, field)
            assert declared is None or declared == value, (recipe.profile_id, field)
    # So the skip above can never make this check vacuous. A catalog whose recipes have all dropped
    # their drafts has no duplication left to gate, and this node goes with the last copy.
    assert checked, "no recipe keeps a draft beside a committed document; the agreement is unchecked"


#: Two container starts per recipe, each doing nothing but load a script. Generous, because a cold
#: image start on a loaded machine is the only slow part.
PROBE_TIMEOUT_SECONDS = 300


def _image_probe(argv: list[str], *, volumes: tuple[str, ...] = ()) -> subprocess.CompletedProcess[str]:
    """Run one command in the pinned image, offline, as the caller's own user.

    `--network none` is what makes this a capability probe rather than an acquisition: whatever the
    command does, it cannot reach an origin, so a success means the image already carries what the
    argv needs. `volumes` are mounted read-only, for a program this repository supplies.
    """
    return subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--env",
            "PYTHONDONTWRITEBYTECODE=1",
            *(argument for volume in volumes for argument in ("--volume", f"{volume}:ro")),
            pinned_compatibility().image,
            *argv,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=PROBE_TIMEOUT_SECONDS,
    )


@pytest.mark.integration
def test_every_container_recipe_argv_resolves_inside_the_pinned_image() -> None:
    """Execute each container recipe's argv far enough to prove the pinned image can run it.

    **Reading a download script is not evidence that it runs.** An earlier draft of the default
    detector's recipe named a per-source export script whose module-scope `from ultralytics import
    YOLO` fails in this image with `ModuleNotFoundError`, because the virtual environment that
    installs ultralytics is built by the samples wrapper the draft had replaced. Nothing in the
    catalog honesty check above could see that, so this node executes the argv instead.

    Both probes stop before any byte is fetched, which is what lets them run with no network:

    - a Python script's module-scope imports run before its argument parsing, so `--help` exiting
      zero proves every import it needs resolves in the image;
    - the samples wrapper validates its model arguments before it reads `MODELS_PATH`, so running it
      with that variable unset stops it once the arguments were accepted. A model name the wrapper
      does not support prints its supported list and never reaches that gate.
    """
    recipes = [recipe for recipe in recipe_catalog.load_recipes().values() if recipe.engine != "direct"]

    assert recipes
    for recipe in recipes:
        if recipe.engine == "fetch_then_derive":
            _probe_derivation(recipe)
            continue
        interpreter, script, *rest = containers.engine_argv(recipe)
        assert _image_probe(["test", "-f", script]).returncode == 0, script
        if interpreter == "python3":
            completed = _image_probe([interpreter, script, "--help"])
            assert completed.returncode == 0, completed.stderr[-2000:]
            assert "usage" in completed.stdout.lower(), completed.stdout[-2000:]
            continue
        assert interpreter == "bash", interpreter
        completed = _image_probe([interpreter, script, *rest])
        reported = completed.stdout + completed.stderr
        assert "MODELS_PATH is not specified" in reported, reported[-2000:]
        accepted = [line for line in reported.splitlines() if "Models to process:" in line]
        assert accepted, reported[-2000:]
        # The wrapper takes model names positionally, so every remaining argument must appear in
        # the list it says it will process.
        assert all(argument in accepted[0] for argument in rest), accepted[0]


def _probe_derivation(recipe: AcquisitionRecipe) -> None:
    """A derivation program's module-scope imports — OpenVINO, its opset, numpy, the dictionary
    reader beside it — resolve in the pinned image when `--help` exits zero before any input is read.
    """
    assert recipe.derivation is not None
    completed = _image_probe(
        ["python3", f"{derived_networks.CONTAINER_PROGRAMS}/{recipe.derivation.script}", "--help"],
        volumes=(f"{derived_networks.DERIVATION_PROGRAMS}:{derived_networks.CONTAINER_PROGRAMS}",),
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert "usage" in completed.stdout.lower(), completed.stdout[-2000:]


def test_every_committed_profile_agrees_on_the_pinned_runtime() -> None:
    # A proposal is drafted against this, and re-pinning the image is one edit per document, so a
    # single document left behind would otherwise be discovered as a mysterious proposal diff.
    assert pinned_compatibility().image.startswith("intel/dlstreamer@sha256:")


def test_an_empty_profile_catalog_is_reported_as_empty_rather_than_as_a_disagreement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Zero documents and several disagreeing ones are different problems.

    No document is the state of the first-ever proposal into a fresh catalog, and reporting it as
    "the committed profiles disagree about the pinned runtime" sends an operator to look for a
    conflict between documents that are not there.
    """
    empty = tmp_path / "profiles"
    empty.mkdir()
    monkeypatch.setattr(profile_contract, "profiles_directory", lambda: empty)

    with pytest.raises(RuntimeError, match="no committed profile document") as failure:
        pinned_compatibility()

    assert "disagree" not in str(failure.value)


def test_verify_only_reports_an_uninstalled_profile_and_verifies_an_installed_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Bytes absent is normal and expected — the default bundle is larger than any one machine needs
    # installed — while bytes present and wrong is what this mode exists to catch.
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    document = _profile_document(fingerprint_digest="0" * 64)
    (profiles / f"{PROFILE_ID}.json").write_text(json.dumps(document), encoding="utf-8")
    absent = _profile_document(fingerprint_digest="0" * 64) | {
        "profile_id": "absent-detection-v1",
        "files": [
            file_spec | {"path": f"absent-detection-v1/{Path(file_spec['path']).name}"}
            for file_spec in document["files"]  # type: ignore[union-attr]
        ],
    }
    (profiles / "absent-detection-v1.json").write_text(json.dumps(absent), encoding="utf-8")
    monkeypatch.setattr(profile_contract, "profiles_directory", lambda: profiles)
    _declare_recipes(tmp_path, monkeypatch)
    cache_root = _install_example(tmp_path)

    verification.verify_installed(cache_root)

    reported = capsys.readouterr().out
    assert f"verified {PROFILE_ID}" in reported
    assert "not installed absent-detection-v1" in reported


def _install_example(tmp_path: Path) -> Path:
    """The example profile's recorded bytes, in a cache this test owns."""
    cache_root = tmp_path / "cache"
    (cache_root / PROFILE_ID).mkdir(parents=True)
    (cache_root / PROFILE_ID / "example.xml").write_bytes(NETWORK_BYTES)
    (cache_root / PROFILE_ID / "example.bin").write_bytes(WEIGHTS_BYTES)
    return cache_root


@pytest.mark.security
def test_verify_only_refuses_an_empty_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # This mode is a prerequisite of the containerised suites, so a cache with nothing in it fails
    # here, on the host, rather than as an unresolvable profile inside a container run.
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / f"{PROFILE_ID}.json").write_text(
        json.dumps(_profile_document(fingerprint_digest="0" * 64)), encoding="utf-8"
    )
    monkeypatch.setattr(profile_contract, "profiles_directory", lambda: profiles)
    _declare_recipes(tmp_path, monkeypatch)
    cache_root = tmp_path / "cache"
    cache_root.mkdir()

    with pytest.raises(RuntimeError, match="prepare-models"):
        verification.verify_installed(cache_root)


def _require_a_second_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, promoted: bool) -> Path:
    """A cache holding the example profile, and a second one a suite requires and the cache lacks."""
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    document = _profile_document(fingerprint_digest="0" * 64)
    (profiles / f"{PROFILE_ID}.json").write_text(json.dumps(document), encoding="utf-8")
    if promoted:
        required = document | {
            "profile_id": "required-detection-v1",
            "files": [
                file_spec | {"path": f"required-detection-v1/{Path(file_spec['path']).name}"}
                for file_spec in document["files"]  # type: ignore[union-attr]
            ],
        }
        (profiles / "required-detection-v1.json").write_text(json.dumps(required), encoding="utf-8")
    monkeypatch.setattr(profile_contract, "profiles_directory", lambda: profiles)
    _declare_recipes(
        tmp_path,
        monkeypatch,
        _recipe_document(
            profile_id="required-detection-v1",
            required_by=["tests/integration/test_example.py"],
        ),
    )
    return _install_example(tmp_path)


@pytest.mark.security
def test_verify_only_refuses_a_profile_a_container_suite_requires_and_the_cache_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing prerequisite of a containerised suite fails here, on the host, naming its command.

    Verification is a prerequisite of `test-integration` precisely so that this ordering holds: the
    suites resolve their profile inside a container that cannot install one, so a profile absent
    from the cache has to stop the host command rather than fail every detection node from inside
    the run. Bytes absent stays normal for every *other* profile, which is why the requirement is
    declared in the recipe instead of inferred from the catalog.
    """
    cache_root = _require_a_second_profile(tmp_path, monkeypatch, promoted=True)

    with pytest.raises(RuntimeError) as failure:
        verification.verify_installed(cache_root)

    reported = str(failure.value)
    assert "required-detection-v1" in reported
    assert "tests/integration/test_example.py" in reported
    assert "make prepare-models MODELS=required-detection-v1" in reported


def test_verify_only_names_promotion_for_a_required_recipe_with_no_committed_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recipe committed before its document is the workflow's own intermediate state.

    `prepare-models` cannot install such a profile however often it is run: with no committed
    document it proposes, prints the divergence, and installs nothing. Naming that command alone
    sends an operator round a loop that cannot terminate, so the absence of the document is reported
    as the thing to fix.
    """
    cache_root = _require_a_second_profile(tmp_path, monkeypatch, promoted=False)

    with pytest.raises(RuntimeError) as failure:
        verification.verify_installed(cache_root)

    reported = str(failure.value)
    assert "no committed profile document" in reported
    assert "required-detection-v1.json" in reported
    assert "can only propose" in reported


def test_verify_only_names_the_directory_to_remove_when_the_cache_holds_another_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other half of the bump, and the one an operator meets first.

    `make verify-models` runs before every containerised suite, so on a machine that already installed
    the previous version it is what reports the bump — and it reported `The cached bytes of
    example-detection-v1 do not match its recorded size` out of discovery, which names no directory
    and no remedy, or refused with `run make prepare-models`, which refuses in turn. The state is the
    same one preparation refuses, so the remedy has to be too.
    """
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    bumped = _profile_document(fingerprint_digest="0" * 64)
    files = bumped["files"]
    assert isinstance(files, list)
    files[0] |= {"size_bytes": len(NETWORK_BYTES) + 20}
    (profiles / f"{PROFILE_ID}.json").write_text(json.dumps(bumped), encoding="utf-8")
    monkeypatch.setattr(profile_contract, "profiles_directory", lambda: profiles)
    _declare_recipes(tmp_path, monkeypatch)
    cache_root = _install_example(tmp_path)

    with pytest.raises(RuntimeError) as failure:
        verification.verify_installed(cache_root)

    reported = str(failure.value)
    assert PROFILE_ID in reported
    assert str(cache_root / PROFILE_ID) in reported
    assert "remove" in reported


@pytest.mark.security
def test_verify_only_refuses_a_vendored_model_proc_whose_recorded_hash_moved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The model-proc is tracked, not cached, and it selects post-processing: a profile whose model
    # bytes verify while its post-processing configuration has moved would report different objects
    # from the same network. It resolves beside the document, which is where the vendored copies live.
    profiles = tmp_path / "profiles"
    (profiles / "model-proc").mkdir(parents=True)
    (profiles / "model-proc" / "example.json").write_bytes(b"{}")
    document = _profile_document(fingerprint_digest="0" * 64) | {
        "model_proc": {"path": "model-proc/example.json", "sha256": "0" * 64}
    }
    (profiles / f"{PROFILE_ID}.json").write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(profile_contract, "profiles_directory", lambda: profiles)
    _declare_recipes(tmp_path, monkeypatch)
    cache_root = _install_example(tmp_path)

    with pytest.raises(RuntimeError, match="model-proc"):
        verification.verify_installed(cache_root)


def test_the_direct_engine_resolves_a_model_proc_beside_its_own_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Profile documents are package data now, so a relative reference resolves beside the document.

    Resolving one anywhere else would find nothing — or, worse, a wrong-but-existing tree.

    Every recorded file is already installed and `urlopen` fails if it is called, so this runs the same
    path a re-acquisition does: verify what is there, fetch nothing. It used to assert this through a
    `verify_only` argument that production never passed, on a branch nothing but this test reached.
    """
    profiles = tmp_path / "profiles"
    (profiles / "model-proc").mkdir(parents=True)
    (profiles / "model-proc" / "example.json").write_bytes(b"{}")
    document = profiles / f"{PROFILE_ID}.json"
    recorded = _profile_document(fingerprint_digest="0" * 64) | {
        "model_proc": {
            "path": "model-proc/example.json",
            "sha256": hashlib.sha256(b"{}").hexdigest(),
        }
    }
    document.write_text(json.dumps(recorded), encoding="utf-8")
    cache_root = _install_example(tmp_path)
    monkeypatch.setattr(direct, "urlopen", _fail_if_called)

    direct.acquire(cache_root, document)

    (profiles / "model-proc" / "example.json").write_bytes(b'{"drifted": true}')
    with pytest.raises(RuntimeError, match="example.json"):
        direct.acquire(cache_root, document)


@pytest.mark.security
def test_verify_only_refuses_cached_bytes_whose_content_moved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A hash that moved with the byte count intact, which discovery's size check cannot see.

    It reports the same remedy as a superseded cache, because it is the same operator state — bytes
    belonging to a document other than the committed one — and `checksum mismatch for
    example-detection-v1/network` alone named no directory and no next step.
    """
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / f"{PROFILE_ID}.json").write_text(
        json.dumps(_profile_document(fingerprint_digest="0" * 64)), encoding="utf-8"
    )
    monkeypatch.setattr(profile_contract, "profiles_directory", lambda: profiles)
    _declare_recipes(tmp_path, monkeypatch)
    cache_root = tmp_path / "cache"
    (cache_root / PROFILE_ID).mkdir(parents=True)
    # The recorded size, different content: a size check alone would pass this.
    (cache_root / PROFILE_ID / "example.xml").write_bytes(b"x" * len(NETWORK_BYTES))
    (cache_root / PROFILE_ID / "example.bin").write_bytes(WEIGHTS_BYTES)

    with pytest.raises(RuntimeError) as failure:
        verification.verify_installed(cache_root)

    reported = str(failure.value)
    assert PROFILE_ID in reported
    assert str(cache_root / PROFILE_ID) in reported
    assert "remove" in reported


def test_a_scoped_model_selection_is_refused_in_verify_only_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verification is total, so a scoped request cannot be answered — and is not ignored.

    Measured before this refusal existed: with a cache holding only the text detector,
    `--models text-detection-v1 --verify-only` exited 1 refusing over `coco-detection-v1`. The
    operator had scoped the request and was refused over a profile they had excluded, which reads as
    a broken cache rather than as an unsupported flag. Driven through `main`, because every other
    verification test calls `verify_installed` directly — which is exactly why the flag was never on
    a tested path.
    """
    with pytest.raises(SystemExit) as failure:
        main(
            [
                "--output-root",
                str(tmp_path / "cache"),
                "--models",
                "text-detection-v1",
                "--verify-only",
            ]
        )

    assert failure.value.code == 2
    reported = capsys.readouterr().err
    assert "--verify-only" in reported
    assert "every committed profile" in reported


@pytest.mark.security
def test_verify_only_without_a_selection_verifies_the_whole_committed_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The positive control for the refusal above: the mode itself still runs through `main`, so the
    # refusal is about the flag rather than about the mode being unreachable.
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / f"{PROFILE_ID}.json").write_text(
        json.dumps(_profile_document(fingerprint_digest="0" * 64)), encoding="utf-8"
    )
    monkeypatch.setattr(profile_contract, "profiles_directory", lambda: profiles)
    _declare_recipes(tmp_path, monkeypatch)
    cache_root = _install_example(tmp_path)

    main(["--output-root", str(cache_root), "--verify-only"])

    assert f"verified {PROFILE_ID}" in capsys.readouterr().out


def test_the_shipped_profiles_package_holds_no_machine_written_draft() -> None:
    """Nothing but committed documents and their vendored configuration may ship with the code.

    Measured both ways while the proposal moved: with `*.json.proposed` in `.gitignore` the wheel
    excluded a draft left under `src/media_mcp/profiles/`, and without it the wheel shipped one — so
    the only thing that had kept an unreviewed document out of a consumer's install was the build
    backend honouring an ignore file. It was in the Docker build context throughout, because the image
    copies `src/` and no pattern matched it. Proposals live in the build root now, and this is what
    keeps them there.
    """
    shipped = sorted(
        path
        for path in profile_contract.profiles_directory().rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    )

    assert shipped
    for path in shipped:
        relative = path.relative_to(profile_contract.profiles_directory())
        assert path.suffix in (".json", ".py"), relative
        assert relative.parts[0] in ("__init__.py", "model-proc") or relative.parent == Path("."), relative


#: The build roots `make prepare-models` can be told to write, including the second one the
#: reproducibility procedure in the plan uses to export the same model twice and diff the bytes.
_BUILD_ROOT_VARIANTS = ("", "-2")


def _ignore_patterns(name: str) -> list[str]:
    lines = (REPOSITORY_ROOT / name).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def test_both_ignore_files_cover_every_build_root_the_makefile_can_produce() -> None:
    """`.gitignore` and `.dockerignore` have to agree about the export scratch, and did not.

    Dockerignore patterns are *matched* rather than treated as prefixes, so a bare `.model-build`
    left `BUILD_ROOT=.model-build-2` — which the reproducibility procedure uses — invisible to Git and
    fully visible to the daemon, uploading a multi-hundred-megabyte virtual environment as build
    context. The default root is read from the Makefile so a rename cannot leave this passing.
    """
    makefile = (REPOSITORY_ROOT / "Makefile").read_text(encoding="utf-8")
    declared = [line for line in makefile.splitlines() if line.startswith("BUILD_ROOT ?=")]
    assert len(declared) == 1, declared
    default_root = Path(declared[0].split("=", 1)[1].strip()).name

    for name in (".gitignore", ".dockerignore"):
        patterns = [pattern.rstrip("/") for pattern in _ignore_patterns(name)]
        for variant in _BUILD_ROOT_VARIANTS:
            root = f"{default_root}{variant}"
            assert any(fnmatch.fnmatchcase(root, pattern) for pattern in patterns), f"{name} does not ignore {root}"
