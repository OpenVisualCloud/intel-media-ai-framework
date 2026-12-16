# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The committed local model profiles, as package data.

Every `*.json` here is a `ModelProfile` document and every file under `model-proc/` is a vendored
DL Streamer post-processing description one of them pins by hash. They are code rather than
configuration: `media_mcp.pipelines.models` owns the schema, resolves each document's relative
references inside this package, and verifies the recorded hashes before any inference element
exists. Model bytes never live here — the ignored cache holds those, and a document says which ones
it expects.

Adding a profile is not a file drop: an acquisition
recipe under `models/recipes/` proposes a document, and a human commits it.
"""
