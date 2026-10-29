"""The approved prompts a hosted-model tool may send, and nothing else.

**No tool accepts raw prompt text.** A caller names an alias; this module resolves it to the exact
text, its version, and the checksum of that text, and refuses anything outside the approved set. Two
properties follow, and both are why the registry exists rather than a constant beside each tool:

- **A result stays reproducible.** Lineage carries the alias, the version, and the digest, so a stored
  observation says which words produced it. A caller-supplied prompt would make that unrecordable.
- **Prompt injection stays outside a governed tool.** The only caller-supplied value that reaches a
  prompt here is a region's four validated numbers.

It lives beside the client rather than beside one tool because a prompt is what this repository
contributes to a hosted-model call, and every tool in that group sends one —
they are designed together for exactly that reason. It holds no provider
shape, so provider details stay contained in the client: the text goes into
`VisionRequest.prompt` and the client decides how a provider carries it.

**A prompt is versioned with the tool contract, never configured.** Changing a text here changes what
a caller receives, so it bumps the tool's contract version as a schema change would; the digest below
is what makes that visible in a stored row.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

from media_mcp.contracts.caption import DEFAULT_CAPTION_PROMPT_PROFILE
from media_mcp.contracts.detections import NormalizedBox


class PromptProfileUnsupported(RuntimeError):
    """An alias outside the approved set, refused before a client is ever constructed.

    `ANALYSIS_PROFILE_UNSUPPORTED` because it is exactly what the registry says that code is — a tool
    refusing a profile identifier that is not installed, decided before any model work — and because a
    caller's mistake and its remedy are identical for a prompt profile, a detection profile, and an
    analysis profile.
    """

    code = "ANALYSIS_PROFILE_UNSUPPORTED"
    retryable = False


#: What `frame-caption-v1` asks for. The intent is fixed: describe what is visible, factually, and
#: refuse the three things a
#: caption must never do — speculate past the frame, identify a person, or infer intent. A caption is
#: evidence about pixels.
FRAME_CAPTION_TEXT = (
    "Describe what is visible in this image, factually, in one or two sentences. "
    "Describe only what the pixels show. Do not speculate about anything outside the frame, "
    "do not identify individuals, and do not infer intent or emotion."
)

#: The same instruction narrowed to one region, used when an image carries one. Separate text rather
#: than a suffix, because a region changes what the whole instruction is about rather than adding a
#: clause to it — and because the numbers have to sit inside a sentence the model can act on.
#:
#: **The image is not cropped.** This tool builds no GStreamer graph, so narrowing is what the prompt
#: says rather than what the bytes are, and the contract tells a caller so.
FRAME_CAPTION_REGION_TEXT = (
    "Describe what is visible inside the region of this image bounded by x from {x_min} to {x_max} "
    "and y from {y_min} to {y_max}, given as fractions of the image width and height, factually, in "
    "one or two sentences. Ignore everything outside that region. Describe only what the pixels show. "
    "Do not speculate about anything outside the frame, do not identify individuals, and do not infer "
    "intent or emotion."
)


@dataclass(frozen=True)
class PromptProfile:
    """One approved prompt: its alias, its version, and the exact texts it may send.

    **The text is opaque and is never assembled from parts.** A profile's text may legitimately be a
    bare task token rather than a sentence — `microsoft/Florence-2-base`, the one vision model ever
    reached over this endpoint, answers `<CAPTION>` alone with a caption — so nothing here appends to
    it, trims it, or requires prose of it.
    """

    alias: str
    version: str
    text: str
    #: The instruction for an image narrowed to a region, formatted with the box's four fractions.
    region_text: str

    @property
    def sha256(self) -> str:
        """The checksum lineage carries, over **every** text this profile can send.

        A digest of the whole-frame text alone would not change when the region instruction did, so a
        re-embedding consumer keying on it would keep an observation that a different prompt produced.
        One digest rather than one per image because lineage is per call and a batch may mix the two.
        """
        canonical = json.dumps(
            {"region_text": self.region_text, "text": self.text},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return f"sha256:{sha256(canonical).hexdigest()}"

    def instruction(self, region: NormalizedBox | None) -> str:
        """The text to send for one image: the whole-frame one, or the region one filled in.

        The only caller-supplied values that reach a prompt anywhere in this repository are the four
        floats below, already validated to 0-1 and ordered by `NormalizedBox`.
        """
        if region is None:
            return self.text
        return self.region_text.format(
            x_min=region.x_min,
            y_min=region.y_min,
            x_max=region.x_max,
            y_max=region.y_max,
        )


#: The approved set. One entry, because one prompt has a demonstrated caller: `caption_image`. A second
#: profile carrying `<CAPTION>` for `Florence-2-base` is registrable without changing anything here,
#: and is deliberately **not** registered yet — that token path has never been sent a region, and a
#: profile that silently ignored an image's region would be worse than one that does not exist.
CAPTION_PROMPT_PROFILES: dict[str, PromptProfile] = {
    DEFAULT_CAPTION_PROMPT_PROFILE: PromptProfile(
        alias=DEFAULT_CAPTION_PROMPT_PROFILE,
        version="1",
        text=FRAME_CAPTION_TEXT,
        region_text=FRAME_CAPTION_REGION_TEXT,
    )
}


def caption_prompt_profile(alias: str) -> PromptProfile:
    """The approved profile `alias` names, or a refusal.

    A pure decision on a static registry, so it is provable at the unit layer and is taken before any
    client exists — refusing after a reply arrives does not undo having sent somebody's media with an
    unapproved instruction.
    """
    profile = CAPTION_PROMPT_PROFILES.get(alias)
    if profile is None:
        raise PromptProfileUnsupported("The prompt profile is not installed.")
    return profile
