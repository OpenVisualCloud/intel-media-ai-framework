# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The optional `options.model_profile` both hosted-model tools take, defined once.

A caller chooses one of the models the operator configured by the name the operator gave it. The pattern is
shared with the configuration that defines the names, so a name the server accepts at startup is always one
a caller can send, and none can carry an address or a secret.
"""

from pydantic import Field

#: What a model profile name may look like: lowercase, URL-safe and short.
MODEL_PROFILE_NAME_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,63}$"


def model_profile_field(capability: str):
    """The optional `options.model_profile` of a hosted-model tool choosing a `capability` model."""
    return Field(
        default=None,
        pattern=MODEL_PROFILE_NAME_PATTERN,
        description=(
            f"Which {capability} model answers, by the name this deployment gives it; this tool's "
            "description lists the names it offers. Omit for the default. A name outside that list is "
            "refused with ANALYSIS_PROFILE_UNSUPPORTED before any model is called, and the result's "
            "execution lineage reports the name used and the model that answered."
        ),
    )
