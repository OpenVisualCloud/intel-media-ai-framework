# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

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

import json
from dataclasses import dataclass
from hashlib import sha256

from media_mcp.contracts.caption import DEFAULT_CAPTION_PROMPT_PROFILE, FIRST_CAPTION_PROMPT_PROFILE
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
#: **Under v1 the image is not cropped**: narrowing is what the prompt says rather than what the bytes are,
#: and the contract tells a caller so. v2 cuts the region out instead (`PromptProfile.crops_regions`).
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
    #: Whether a region is cut out of the image before it is sent. Then the model describes exactly those
    #: pixels with the whole-image instruction, which a model that reads no instructions (Florence-2) can.
    crops_regions: bool = False
    #: Sent to a model that follows them, so the same instruction gives the same length and wording.
    max_tokens: int | None = None
    temperature: float | None = None

    @property
    def sha256(self) -> str:
        """The checksum lineage carries, over **every** text this profile can send.

        A digest of the whole-frame text alone would not change when the region instruction did, so a
        re-embedding consumer keying on it would keep an observation that a different prompt produced.
        One digest rather than one per image because lineage is per call and a batch may mix the two.
        """
        sent: dict[str, object] = {"region_text": self.region_text, "text": self.text}
        # Only where set, so a profile from before these settings existed keeps its checksum.
        for name, value in (
            ("crops_regions", self.crops_regions or None),
            ("max_tokens", self.max_tokens),
            ("temperature", self.temperature),
        ):
            if value is not None:
                sent[name] = value
        canonical = json.dumps(sent, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return f"sha256:{sha256(canonical).hexdigest()}"

    def instruction(self, region: NormalizedBox | None) -> str:
        """The text to send for one image: the whole-frame one, or the region one filled in.

        The only caller-supplied values that reach a prompt anywhere in this repository are the four
        floats below, already validated to 0-1 and ordered by `NormalizedBox`.
        """
        if region is None or self.crops_regions:
            return self.text
        return self.region_text.format(
            x_min=region.x_min,
            y_min=region.y_min,
            x_max=region.x_max,
            y_max=region.y_max,
        )


#: What `frame-caption-v2` asks a model that follows instructions for: one dense, factual paragraph, the
#: kind of text a later model can search and question. The same rules as v1 about what a caption must never
#: do; a longer, denser answer, because what is not written down cannot be found later.
DENSE_CAPTION_TEXT = (
    "Describe this image in one dense paragraph of three to five factual sentences. Name the main subjects "
    "and what they are doing, the setting, and the notable objects with their colours, counts and positions, "
    "and quote any clearly legible text exactly. Write plain prose, with no lists, headings or markdown. "
    "Describe only what the pixels show. Do not speculate about anything outside the frame, do not identify "
    "individuals, and do not infer intent or emotion."
)

#: Florence-2 reads a task token rather than an instruction, and this is its densest description.
FLORENCE_DENSE_CAPTION_TASK = "<MORE_DETAILED_CAPTION>"

#: The model families a vision model belongs to, which decide how a prompt profile is written for it.
CHAT_FAMILY = "chat"
FLORENCE_FAMILY = "florence"


def vision_family(model: str) -> str:
    """`florence` for a Florence-2 model, which reads task tokens; `chat` for every other vision model."""
    return FLORENCE_FAMILY if "florence" in model.lower() else CHAT_FAMILY


_V1 = PromptProfile(
    alias=FIRST_CAPTION_PROMPT_PROFILE,
    version="1",
    text=FRAME_CAPTION_TEXT,
    region_text=FRAME_CAPTION_REGION_TEXT,
)

#: The approved set, per model family. `frame-caption-v1` is the same text for every model, and kept so a
#: caller that asks for it keeps what it had. `frame-caption-v2`, the default, is one caption style written
#: for each family: a dense paragraph, and a cut-out region rather than words about one, so a model that
#: reads no instructions still describes the region and not the whole frame. Each family's texts have their
#: own checksum, which lineage reports, so a stored caption says exactly what was sent.
CAPTION_PROMPT_PROFILES: dict[str, dict[str, PromptProfile]] = {
    FIRST_CAPTION_PROMPT_PROFILE: {CHAT_FAMILY: _V1, FLORENCE_FAMILY: _V1},
    DEFAULT_CAPTION_PROMPT_PROFILE: {
        CHAT_FAMILY: PromptProfile(
            alias=DEFAULT_CAPTION_PROMPT_PROFILE,
            version="2",
            text=DENSE_CAPTION_TEXT,
            region_text=DENSE_CAPTION_TEXT,
            crops_regions=True,
            max_tokens=320,
            temperature=0.0,
        ),
        FLORENCE_FAMILY: PromptProfile(
            alias=DEFAULT_CAPTION_PROMPT_PROFILE,
            version="2",
            text=FLORENCE_DENSE_CAPTION_TASK,
            region_text=FLORENCE_DENSE_CAPTION_TASK,
            crops_regions=True,
        ),
    },
}


def caption_prompt_profile(alias: str, family: str = CHAT_FAMILY) -> PromptProfile:
    """The approved profile `alias` names, or a refusal.

    A pure decision on a static registry, so it is provable at the unit layer and is taken before any
    client exists — refusing after a reply arrives does not undo having sent somebody's media with an
    unapproved instruction.
    """
    profiles = CAPTION_PROMPT_PROFILES.get(alias)
    if profiles is None:
        raise PromptProfileUnsupported("The prompt profile is not installed.")
    return profiles[family]
