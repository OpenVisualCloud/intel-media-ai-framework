# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The committed profile documents, as this package reads them.

Read-only here by design: every phase compares against these documents and none of them writes one.
A proposal is written where the runtime cannot load it, which is `candidates`' job rather than this
module's.
"""

from pathlib import Path

from media_mcp.pipelines import models as profile_contract
from media_mcp.pipelines.models import ModelCompatibility, ModelProfile, common_compatibility


def document_path(profile_id: str) -> Path:
    return profile_contract.profiles_directory() / f"{profile_id}.json"


def committed_profile(profile_id: str) -> ModelProfile | None:
    path = document_path(profile_id)
    if not path.is_file():
        return None
    return ModelProfile.model_validate_json(path.read_text(encoding="utf-8"))


def committed_profiles() -> list[ModelProfile]:
    """Every committed document, refusing one whose filename does not name the profile inside it.

    The same check the recipe loader has always made, and for a sharper reason here: a proposal is
    written as `<id>-v<n>.json` so two drafts cannot overwrite each other, so that is the filename an
    operator has in hand when promoting one. Committed under it the catalog holds two documents for one
    profile while `committed_profile` — which reads by identifier — still returns the old one, so the
    promotion changes nothing and the next `prepare-models` proposes the next version again.
    """
    profiles: list[ModelProfile] = []
    for document in sorted(profile_contract.profiles_directory().glob("*.json")):
        profile = ModelProfile.model_validate_json(document.read_text(encoding="utf-8"))
        if profile.profile_id != document.stem:
            raise RuntimeError(
                f"the committed document {document.name} names profile {profile.profile_id}; a "
                f"profile document is read by identifier, so it belongs at {document.parent}/"
                f"{profile.profile_id}.json — the filename names the profile, never the version"
            )
        profiles.append(profile)
    return profiles


def pinned_compatibility() -> ModelCompatibility:
    """The runtime every committed profile declares itself compatible with.

    The rule is the runtime's own, `common_compatibility`, because operator profile discovery asks the
    same question and one rule with two definitions could answer it differently.
    """
    return common_compatibility(committed_profiles())
