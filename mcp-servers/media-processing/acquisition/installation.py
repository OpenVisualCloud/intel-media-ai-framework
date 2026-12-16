# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What a committed profile looks like in one cache, and how to name a cache that disagrees.

Both the admission phase and the offline verification mode need this, because the cache is where the
two meet. A recorded path is cache-relative and carries no profile version, so committing the next
`profile_version` — the one resolution a divergence has — leaves the previous version's files under
exactly the paths the new document records. Neither phase may repair that in place: publication is
all-or-nothing over a whole profile directory, so preparation cannot overwrite those files and
`--verify-only` cannot accept them. They therefore report one remedy in one wording, from here.
"""

from pathlib import Path, PurePosixPath

from media_mcp.pipelines.models import ModelProfile


def published_directory(profile: ModelProfile, cache_root: Path) -> Path:
    """The one cache directory this profile publishes into.

    The contract requires every recorded file to share one parent, so they also share its first
    component — and that top-level component is the unit publication works in, replacing the whole
    directory under a single atomic rename rather than adding files to it. So it is also the directory
    an operator has to remove, even for a profile whose files sit a level deeper.
    """
    return cache_root / PurePosixPath(profile.files[0].path).parts[0]


def cached_size_disagrees(profile: ModelProfile, cache_root: Path) -> bool:
    """Whether any recorded file is cached at a size this document does not record.

    Absence is not disagreement: bytes that are not there are the normal uninstalled state, and the
    one engine that fetches file by file resumes into a partly filled directory. A wrong size is
    neither, and `InstalledProfiles.discover` refuses to call such a cache installed at all — which is
    why verification asks this *before* it discovers, rather than reading the answer out of a failure
    that names no remedy.
    """
    for file_spec in profile.files:
        cached = cache_root / file_spec.path
        if cached.is_file() and cached.stat().st_size != file_spec.size_bytes:
            return True
    return False


def remove_and_reimport(profile: ModelProfile, cache_root: Path) -> str:
    """Why this cache cannot be reconciled with its committed document, and the step that does it.

    The remedy is the whole message. Naming `prepare-models` alone — which is all either phase used to
    do — sends an operator round a loop that cannot terminate, because preparation refuses in exactly
    this state however often it runs. The directory to remove is what breaks the loop, and it is
    something only this layer knows: it holds both the profile identifier and the rule that recovering
    a partial or superseded profile means removing it and re-importing.
    """
    directory = published_directory(profile, cache_root)
    return (
        f"{profile.profile_id} v{profile.profile_version} does not match the bytes already installed "
        f"in {directory}; a cache path carries no profile version, and publication replaces a whole "
        f"profile directory rather than adding to it, so remove {directory} and run "
        f"`make prepare-models MODELS={profile.profile_id}`"
    )
