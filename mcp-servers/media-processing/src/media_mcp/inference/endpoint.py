"""Where the bigger models live, and which of them serves each capability.

An endpoint is operator configuration, never a tool argument: a caller selects a *capability* and this
repository resolves it to a model name. That indirection is the whole reason a tool contract does not
change when the deployment moves to a different gateway or a different model.
"""

from __future__ import annotations

from dataclasses import dataclass


DEFAULT_TIMEOUT_SECONDS = 60.0

#: What a transcript's lineage reports when the operator names no alias of their own: the capability
#: itself. **A capability name is what a result may carry** — never a URL, and never
#: the raw model identifier, which is reported separately as the model that actually answered. An
#: operator running two deployments over different speech stacks sets the alias to tell their stored
#: rows apart; one running a single deployment needs no such setting and gets an honest constant.
DEFAULT_TRANSCRIBE_PROFILE = "speech-to-text"


@dataclass(frozen=True)
class InferenceEndpoint:
    """One OpenAI-compatible gateway, plus the model that serves each capability we use.

    A capability with no configured model is one this deployment cannot serve, which is why each is a
    separate optional field rather than a mapping with string keys: a typo in a capability name should
    be a configuration error at startup, not a tool that is quietly absent.
    """

    base_url: str
    api_key: str | None
    vision_model: str
    transcribe_model: str | None
    #: The capability alias a transcript's lineage reports, which is the value a consumer keys
    #: re-embedding on. Separate from `transcribe_model` on purpose: the model name says which model
    #: answered today, while the alias says which capability was asked, and an operator repointing the
    #: capability at a new model changes one and not the other.
    transcribe_profile: str = DEFAULT_TRANSCRIBE_PROFILE
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    def url_for(self, path: str) -> str:
        """Join a request path onto the configured root without depending on trailing slashes.

        Operators write a base URL both ways and neither is wrong, so normalising here keeps the
        difference from reaching the request and producing a double slash the gateway may or may not
        tolerate.
        """
        return f"{self.base_url.rstrip('/')}/{path.lstrip('/')}"
