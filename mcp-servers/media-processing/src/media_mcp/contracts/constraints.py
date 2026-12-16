# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared field constraints that must hold identically on both sides of a boundary.

A constraint lives here when the same rule has to bind an assumed external contract *and* the
repository-owned result it translates into. Defining it twice is how the two drift apart, and a
constraint expressed on a model — rather than checked in a binding — is also the only kind that
reaches the published JSON Schema and therefore binds a reader who never runs Python.
"""

# An allowlist, not a denylist. Anything that is not plainly an identifier is refused, so a host
# path, a `workspace://` URI, a traversal sequence, or a drive letter cannot be carried in place of
# an opaque external identifier.
EXTERNAL_ARTIFACT_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"

# An access grant is HTTPS and short-lived, or it is not representable.
ACCESS_URL_PATTERN = r"^https://[^\s]+$"
MAXIMUM_ACCESS_URL_TTL_SECONDS = 3600

# Workspace artifact URIs, as an allowlist. The `ArtifactRef` field validator remains the authority
# on normalization, but a pattern is what reaches the published document — and this is the one
# constraint in the published kernel where a schema-only reader's mistake is a path escape.
WORKSPACE_ARTIFACT_URI_PATTERN = r"^workspace://artifacts(/[A-Za-z0-9][A-Za-z0-9._-]*)+$"
