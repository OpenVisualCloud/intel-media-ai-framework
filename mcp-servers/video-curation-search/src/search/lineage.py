# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Upstream caption-model lineage, and the sha256 normalization it shares with ingest."""

import re

_SHA256_PREFIX = re.compile(r"^sha256:", re.IGNORECASE)


def normalize_sha256(value: str | None) -> str | None:
    if not value:
        return None
    return _SHA256_PREFIX.sub("", value).lower()


def caption_model_lineage(execution: dict) -> dict:
    return {
        "model": execution.get("model"),
        "model_revision": execution.get("model_revision"),
        "model_profile": execution.get("model_profile"),
        "prompt_profile": execution.get("prompt_profile"),
        "prompt_profile_version": execution.get("prompt_profile_version"),
        "prompt_profile_sha256": normalize_sha256(execution.get("prompt_profile_sha256")),
    }
