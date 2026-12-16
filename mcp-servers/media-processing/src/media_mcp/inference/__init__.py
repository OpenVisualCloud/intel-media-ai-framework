# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Access to the bigger models this repository calls but does not host.

One endpoint, one client, one place where a provider's payload shape is allowed to exist. Every tool
that needs a caption, an answer about a frame, a transcript, or a summary goes through here, and none
of them ever sees a URL, a credential, or a provider field name.

Each tool owns its call design — which request, what the prompt is for, the reply shape required, and
the refusal rules. This package owns the mechanics of getting there.
"""

from media_mcp.inference.endpoint import InferenceEndpoint

__all__ = ["InferenceEndpoint"]
