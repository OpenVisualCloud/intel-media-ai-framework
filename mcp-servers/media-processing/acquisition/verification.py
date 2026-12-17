# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline verification: one file, one vendored model-proc, and the whole installed cache.

Nothing here may reach the network. This is the separate mode with no fallback that the model-supply
rule requires, and it is the last host step before the containerised suites run.
"""

from pathlib import Path
from typing import get_args

from acquisition.catalog import committed_profile, committed_profiles
from acquisition.installation import cached_size_disagrees, remove_and_reimport
from acquisition.recipes import required_profiles
from media_mcp.assets.admission import (
    AdmittedAssetSpec,
    AssetAdmissionError,
    ExternalAssetVerifier,
)
from media_mcp.paths import contained_regular_file, sha256_path
from media_mcp.pipelines import models as profile_contract
from media_mcp.pipelines.models import InstalledProfiles, ModelProfile, ProfileRole


def sha256_file(path: Path) -> str:
    # No cancellation: this package is a plain synchronous command with no event loop.
    return sha256_path(path, check_cancelled=False)


def verify(path: Path, *, size_bytes: int, sha256: str) -> None:
    if path.stat().st_size != size_bytes or sha256_file(path) != sha256:
        raise RuntimeError(f"checksum verification failed for {path}")


def installed_profile_ids(cache_root: Path) -> set[str]:
    """The profiles whose bytes discovery finds installed in `cache_root`, of every role.

    Present at their recorded sizes; the hashes are verify_installed's and the server's to check. A cache
    holding another version of a profile is refused first, with the directory to remove.
    """
    _refuse_a_superseded_cache(cache_root)
    installed = InstalledProfiles.discover(cache_root)
    # Every role the contract defines, taken from the contract rather than listed again here.
    return {profile.profile_id for role in get_args(ProfileRole) for profile in installed.for_role(role)}


def verify_installed(cache_root: Path) -> None:
    """Verify every installed profile, offline, with no fallback to acquisition.

    Discovery decides what *installed* means — path policy and the recorded size, which is also what
    catches a directory, an escaping link or a truncated file — and the shared verifier then reads
    each file from an already-open descriptor.

    A profile with no cached bytes is normally just not installed: the catalog is larger than any one
    machine needs. Two absences are failures instead, because this mode is a prerequisite of the
    containerised suites, and a missing prerequisite has to stop the host command rather than surface
    as an unresolvable profile deep inside a run that cannot install one. Those two are an **empty**
    cache, and any profile a recipe declares `required_by` a suite.

    A third state is neither installed nor absent, and it is refused before discovery runs at all:
    bytes under this profile's own paths that disagree with its document. That is what a machine which
    already installed the previous version meets the moment the next `profile_version` is committed —
    discovery reports it as a size that does not match, and the prerequisite check below would then
    send the operator to a `prepare-models` that refuses in turn.
    """
    present = installed_profile_ids(cache_root)
    for profile_id, suites in sorted(required_profiles().items()):
        if profile_id not in present:
            raise RuntimeError(_missing_prerequisite(profile_id, suites, cache_root))
    if not present:
        raise RuntimeError(f"no committed profile is installed in {cache_root}; run `make prepare-models`")
    for profile in committed_profiles():
        if profile.profile_id not in present:
            print(f"not installed {profile.profile_id}")
            continue
        _verify_installed_profile(profile, cache_root)
        print(f"verified {profile.profile_id}")


def _verify_installed_profile(profile: ModelProfile, cache_root: Path) -> None:
    """Hash one installed profile's vendored model-proc and every recorded file it caches.

    Content that moved while the byte count held is the same operator state as the superseded cache
    refused above — bytes belonging to a document other than the committed one — so it reports the
    same remedy instead of an asset identifier with no next step. The model-proc is deliberately
    outside that translation: it is tracked package data rather than cached bytes, and removing a
    cache directory would not touch it.
    """
    _verify_model_proc(profile)
    try:
        ExternalAssetVerifier(
            assets=[
                AdmittedAssetSpec(
                    asset_id=f"{profile.profile_id}/{file_spec.role}",
                    contained_path=file_spec.path,
                    size_bytes=file_spec.size_bytes,
                    sha256=file_spec.sha256,
                )
                for file_spec in profile.files
            ],
            cache_root=cache_root,
        ).verify()
    except AssetAdmissionError as error:
        raise RuntimeError(remove_and_reimport(profile, cache_root)) from error


def _refuse_a_superseded_cache(cache_root: Path) -> None:
    """Stop on a profile whose cached bytes belong to a document other than the committed one.

    Ahead of every other check, because each of the others reads this state as something else: an
    incomplete cache to discovery, a missing prerequisite to the `required_by` refusal, and an
    uninstalled profile to the report below. All three are true and none of them is useful.
    """
    for profile in committed_profiles():
        if cached_size_disagrees(profile, cache_root):
            raise RuntimeError(remove_and_reimport(profile, cache_root))


def _missing_prerequisite(profile_id: str, suites: list[str], cache_root: Path) -> str:
    """Why a required profile is absent, and the step that actually fixes it.

    A recipe with no committed document yet is the required intermediate state of the
    propose-then-promote workflow, and preparation cannot install such a profile however often it is
    run: it proposes, prints the divergence, and installs nothing. Naming that command alone sends an
    operator round a loop that cannot terminate, so the two absences are reported as the different
    problems they are.
    """
    resolved_by = ", ".join(suites)
    if committed_profile(profile_id) is None:
        promoted = profile_contract.profiles_directory() / f"{profile_id}.json"
        return (
            f"{profile_id} has a recipe but no committed profile document, and {resolved_by} "
            f"resolve it; run `make prepare-models MODELS={profile_id}` and commit the proposal it "
            f"writes as {promoted} — until that document exists, preparation can only propose"
        )
    return (
        f"{profile_id} is not installed in {cache_root} and {resolved_by} resolve it; "
        f"run `make prepare-models MODELS={profile_id}`"
    )


def _verify_model_proc(profile: ModelProfile) -> None:
    if profile.model_proc is None:
        return
    vendored = contained_regular_file(profile_contract.profiles_directory(), profile.model_proc.path, kind="model")
    if sha256_file(vendored) != profile.model_proc.sha256:
        raise RuntimeError(f"{profile.profile_id}: checksum verification failed for {vendored}")
