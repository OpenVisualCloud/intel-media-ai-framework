# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Where the bigger models live, and which of them a caller may choose for each capability.

The gateway, its key and the models it serves are operator configuration, never tool arguments. A caller
may pick one of the **models the operator approved** for a capability, by the name the operator gave it,
and this repository resolves the name to the model identifier. A name outside that set is refused before
any model is called, so a caller can never reach a model the operator did not list, and a deployment
moving to a different gateway or model changes no tool contract.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from media_mcp.contracts.model_profile import MODEL_PROFILE_NAME_PATTERN

DEFAULT_TIMEOUT_SECONDS = 60.0

#: What a transcript's lineage reports when the operator names no alias of their own: the capability
#: itself. **A model profile name is what a result may carry** — never a URL, and never the raw model
#: identifier, which is reported separately as the model that actually answered. An operator running two
#: deployments over different speech stacks sets the alias to tell their stored rows apart; one running a
#: single deployment needs no such setting and gets an honest constant.
DEFAULT_TRANSCRIBE_PROFILE = "speech-to-text"

#: The name of the only vision model a deployment configured with one model offers, reported as
#: `execution.model_profile`. Unchanged from when it was a constant beside `caption_image`, so a deployment
#: that lists no models keeps byte-identical lineage.
DEFAULT_VISION_PROFILE = "image-captioning"

#: What a model profile name may look like: lowercase, URL-safe, and short. It is published in results and
#: tool descriptions, so it must never be able to carry an address or a secret, and a caller types it.
PROFILE_NAME_PATTERN = re.compile(MODEL_PROFILE_NAME_PATTERN)


class ModelProfileUnsupported(RuntimeError):
    """A model profile name outside the set the operator configured, refused before any model work.

    `ANALYSIS_PROFILE_UNSUPPORTED` because it is the code every other "pick an installed profile" argument
    uses. The message lists the names that would have worked, so a caller corrects itself in one retry.
    """

    code = "ANALYSIS_PROFILE_UNSUPPORTED"
    retryable = False


@dataclass(frozen=True)
class HostedModel:
    """One model a caller may choose: the operator's name for it, and the identifier the gateway serves."""

    name: str
    model: str


@dataclass(frozen=True)
class InferenceEndpoint:
    """One OpenAI-compatible gateway, plus the models that serve each capability we use.

    A capability with no configured model is one this deployment cannot serve, which is why each is a
    separate field rather than a mapping with string keys: a typo in a capability name should be a
    configuration error at startup, not a tool that is quietly absent.

    `vision_model` and `transcribe_model` are each capability's **default** model. A deployment that lists
    several models (`vision_profiles`, `transcribe_profiles`) names them in order, the first being the
    default, and the default model field then repeats that first entry's model.
    """

    base_url: str
    api_key: str | None
    vision_model: str
    transcribe_model: str | None
    #: The model profile name a transcript's lineage reports when only `transcribe_model` is configured.
    #: Separate from the model on purpose: the model says which model answered today, while the name says
    #: which choice was asked for, and an operator repointing the choice at a new model changes one and
    #: not the other.
    transcribe_profile: str = DEFAULT_TRANSCRIBE_PROFILE
    #: The operator's cap on one request, or None for none: a tool's request is then bounded only by the call's
    #: own deadline, which is computed from the model's measured speed on this machine.
    timeout_seconds: float | None = None
    #: Every vision model a caller may choose, in the operator's order, the first being the default. Empty
    #: means the deployment configured one model, offered as `DEFAULT_VISION_PROFILE`.
    vision_profiles: tuple[HostedModel, ...] = ()
    #: Every speech model a caller may choose, as for vision. Empty means `transcribe_model` alone, offered
    #: as `transcribe_profile`.
    transcribe_profiles: tuple[HostedModel, ...] = ()

    def __post_init__(self) -> None:
        for capability, profiles, default in (
            ("vision", self.vision_profiles, self.vision_model),
            ("transcription", self.transcribe_profiles, self.transcribe_model),
        ):
            if profiles and profiles[0].model != default:
                raise ValueError(f"the default {capability} model must be the first listed profile's model")

    @property
    def vision_choices(self) -> tuple[HostedModel, ...]:
        """The vision models a caller may choose, the default first."""
        return self.vision_profiles or (HostedModel(DEFAULT_VISION_PROFILE, self.vision_model),)

    @property
    def transcribe_choices(self) -> tuple[HostedModel, ...]:
        """The speech models a caller may choose, the default first; empty where none is configured."""
        if self.transcribe_profiles:
            return self.transcribe_profiles
        if self.transcribe_model is None:
            return ()
        return (HostedModel(self.transcribe_profile, self.transcribe_model),)

    def vision_for(self, name: str | None) -> HostedModel:
        """The vision model a caller asked for by name, or the default when it named none."""
        return _chosen(self.vision_choices, name, "vision")

    def transcribe_for(self, name: str | None) -> HostedModel:
        """The speech model a caller asked for by name, or the default when it named none."""
        return _chosen(self.transcribe_choices, name, "speech")

    @property
    def configured_models(self) -> tuple[str, ...]:
        """Every model identifier this deployment may send to the gateway, once each, in order."""
        models = [choice.model for choice in (*self.vision_choices, *self.transcribe_choices)]
        return tuple(dict.fromkeys(models))

    def url_for(self, path: str) -> str:
        """Join a request path onto the configured root without depending on trailing slashes.

        Operators write a base URL both ways and neither is wrong, so normalising here keeps the
        difference from reaching the request and producing a double slash the gateway may or may not
        tolerate.
        """
        return f"{self.base_url.rstrip('/')}/{path.lstrip('/')}"


def _chosen(choices: tuple[HostedModel, ...], name: str | None, capability: str) -> HostedModel:
    if not choices:
        raise ModelProfileUnsupported(f"this deployment serves no {capability} model")
    if name is None:
        return choices[0]
    for choice in choices:
        if choice.name == name:
            return choice
    names = ", ".join(choice.name for choice in choices)
    raise ModelProfileUnsupported(f"model profile {name!r} is not configured; choose one of: {names}")
