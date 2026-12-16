# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""One recipe, from acquisition to admission: the phase order, and what publication is.

This is the only module that both reads a candidate and installs one, which is why the refusal is
sequenced here: `publish` is a collaborator so a test can prove nothing is published before the
candidate has been compared with its committed document.
"""

from pathlib import Path
from typing import Callable

from acquisition.candidates import (
    Candidate,
    candidate_files,
    candidate_fingerprint,
    candidate_input,
    divergence,
    propose,
)
from acquisition.catalog import committed_profile, document_path
from acquisition.containers import describe_network, export_candidate
from acquisition.derivations import derived_files
from acquisition.derived_networks import derive_candidate
from acquisition.direct import acquire
from acquisition.installation import published_directory, remove_and_reimport
from acquisition.recipes import AcquisitionRecipe
from media_mcp.assets.admission import (
    AdmittedAssetSpec,
    AssetAdmissionError,
    ExternalAssetImporter,
)
from media_mcp.pipelines.models import ModelProfile

#: What publication is, as a collaborator, so that a test can prove refusal happens first.
Publisher = Callable[[ModelProfile, dict[str, Path], Path], None]


def publish_candidate(profile: ModelProfile, sources: dict[str, Path], cache_root: Path) -> None:
    """Publish through the one importer that already owns this transaction.

    It verifies every source with its descriptors held, stages, publishes under a single atomic
    rename, and sets the published modes from `media_mcp.paths`. Sizes and hashes must be known
    before the bytes arrive, which is exactly the property this package is built around; it has no
    record-what-arrived mode and must not grow one.

    Because publication replaces a whole profile directory rather than adding to it, an already
    published profile is re-verified against the document instead: that is what makes a second
    `prepare-models` on an unchanged machine a no-op, and what refuses a document whose bytes moved.
    That refusal names only the asset whose hash differs, so it is translated here into the one step
    that resolves it — a superseded profile directory has to be removed before it can be re-imported,
    and nothing further down knows the profile it belongs to.
    """
    importer = ExternalAssetImporter(
        assets=[
            AdmittedAssetSpec(
                asset_id=file_spec.role,
                contained_path=file_spec.path,
                size_bytes=file_spec.size_bytes,
                sha256=file_spec.sha256,
            )
            for file_spec in profile.files
        ],
        cache_root=cache_root,
    )
    # Read before the import, not after: the atomic rename is the last thing publication does, so
    # asking afterwards could not tell a pre-existing directory from one this call had just created.
    already_published = published_directory(profile, cache_root).exists()
    try:
        importer.import_sources(sources)
    except AssetAdmissionError as error:
        if not already_published:
            raise
        raise RuntimeError(remove_and_reimport(profile, cache_root)) from error


def prepare(
    recipe: AcquisitionRecipe,
    *,
    cache_root: Path,
    build_root: Path,
    publish: Publisher = publish_candidate,
) -> None:
    """Acquire one profile, admitting it only when it matches its committed document."""
    committed = committed_profile(recipe.profile_id)
    if recipe.engine == "direct":
        if committed is None:
            raise RuntimeError(
                f"{recipe.profile_id}: a direct profile needs its committed document, "
                "which carries the origin URL, size and hash of every file"
            )
        acquire(cache_root, document_path(recipe.profile_id))
        return

    # The two routes to a candidate network differ only in where it comes from; everything after this
    # line — measure, fingerprint, compare, propose or publish — is the same for both.
    if recipe.engine == "fetch_then_derive":
        produced = derive_candidate(recipe, build_root)
    else:
        produced = export_candidate(recipe, build_root)
    files = candidate_files(recipe, committed, produced)
    network = next(file_spec for file_spec in files if file_spec.role == "network")
    description = describe_network(network.source)
    candidate = Candidate(
        files=files + derived_files(recipe, committed, build_root, produced),
        fingerprint=candidate_fingerprint(description),
        input=candidate_input(recipe, committed, description),
    )
    reported = [] if committed is None else divergence(committed, candidate)
    if committed is None or reported:
        propose(recipe, candidate, committed, reported, build_root)
        return
    # Every candidate file, derived ones included: publication is all-or-nothing over the whole
    # recorded set, and a profile installed without the companion its network needs is one whose
    # detector reaches end of stream having found nothing.
    publish(
        committed,
        {file_spec.role: file_spec.source for file_spec in candidate.files},
        cache_root,
    )
    print(f"installed {recipe.profile_id} into {cache_root}")
