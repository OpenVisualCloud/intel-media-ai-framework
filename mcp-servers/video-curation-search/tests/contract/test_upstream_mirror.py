# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""search/upstream.py restates the media-processing models index_chunk consumes; these tests hold
every restated field to the current upstream model, so a change on that side fails here instead of
drifting silently.

A mirror declares a subset of each upstream model's fields. For every field it does declare, the
type, the bounds, whether it is required and its default must equal upstream's.
"""

import ast
import types
import typing
from pathlib import Path
from typing import cast

import pytest
from media_payloads import (
    caption_of,
    detect_objects_of,
    event_bundle,
    frame,
    frame_bundle,
    segment_bundle,
    transcript_segment,
    video_event,
)
from pydantic import BaseModel, TypeAdapter

from media_mcp.contracts import artifact, caption, common, detections, events, frames, transcript
from search import config, contracts, upstream

_UPSTREAM_MODULES = (artifact, caption, common, detections, events, frames, transcript)
_UPSTREAM_SRC = Path(artifact.__file__).parents[1]

UPSTREAM_MODELS = {
    cls.__name__: cls
    for module in _UPSTREAM_MODULES
    for cls in vars(module).values()
    if isinstance(cls, type) and issubclass(cls, BaseModel) and cls.__module__ == module.__name__
}
MIRRORS = sorted(
    (
        cls
        for cls in vars(upstream).values()
        if isinstance(cls, type) and issubclass(cls, upstream.UpstreamModel) and cls is not upstream.UpstreamModel
    ),
    key=lambda cls: cls.__name__,
)


def _as_upstream(annotation):
    """The annotation with every mirror class replaced by the upstream class it restates."""
    if isinstance(annotation, type) and issubclass(annotation, upstream.UpstreamModel):
        return UPSTREAM_MODELS[annotation.__name__]
    origin = typing.get_origin(annotation)
    if origin is None or origin is typing.Literal:
        return annotation
    args = tuple(_as_upstream(arg) for arg in typing.get_args(annotation))
    if origin in (types.UnionType, typing.Union):
        return typing.Union[args]
    return origin[args]


def _constraints(field) -> list[str]:
    return sorted(repr(item) for item in field.metadata)


def test_every_mirror_restates_an_upstream_model():
    assert MIRRORS
    assert [cls.__name__ for cls in MIRRORS if cls.__name__ not in UPSTREAM_MODELS] == []


@pytest.mark.parametrize("mirror", MIRRORS, ids=lambda cls: cls.__name__)
def test_every_declared_field_matches_upstream(mirror):
    original = UPSTREAM_MODELS[mirror.__name__]
    for name, field in mirror.model_fields.items():
        assert name in original.model_fields, f"{mirror.__name__}.{name} is not an upstream field"
        theirs = original.model_fields[name]
        where = f"{mirror.__name__}.{name}"
        assert _as_upstream(field.annotation) == theirs.annotation, where
        assert _constraints(field) == _constraints(theirs), where
        assert field.is_required() == theirs.is_required(), where
        if not field.is_required():
            assert field.get_default(call_default_factory=True) == theirs.get_default(call_default_factory=True), where


def test_the_bundle_source_restates_upstreams_source_identity_plus_a_duration():
    # pylint: disable=not-an-iterable,unsubscriptable-object  # pydantic's `model_fields` is a dict; pylint infers it as a property
    theirs = common.SourceIdentity.model_fields
    ours = contracts.BundleSource.model_fields
    assert set(ours) == set(theirs) | {"duration_ns"}
    for name in theirs:
        assert ours[name].annotation == theirs[name].annotation, name
        assert ours[name].is_required() == theirs[name].is_required(), name


@pytest.mark.security
@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        (upstream.MAX_DESCRIPTION_CHARACTERS, caption.MAX_DESCRIPTION_CHARACTERS),
        (upstream.MAX_CAPTION_IMAGES_PER_REQUEST, caption.MAX_CAPTION_IMAGES_PER_REQUEST),
        (upstream.MAX_DETECTIONS_PER_FRAME, detections.MAX_DETECTIONS_PER_FRAME),
        (upstream.MAX_IMAGES_PER_REQUEST, detections.MAX_IMAGES_PER_REQUEST),
        (upstream.MAX_CROPS_PER_REQUEST, detections.MAX_CROPS_PER_REQUEST),
        (upstream.MAX_SEGMENT_TEXT_CHARACTERS, transcript.MAX_SEGMENT_TEXT_CHARACTERS),
    ],
)
def test_every_named_bound_is_upstreams(ours, theirs):
    assert ours == theirs


def _upstream_tool_contract(pipeline: str) -> str:
    """The TOOL_CONTRACT constant of one upstream pipeline, read from its source: some pipelines
    import provider clients this environment does not install."""
    tree = ast.parse((_UPSTREAM_SRC / "pipelines" / f"{pipeline}.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "TOOL_CONTRACT" for target in node.targets
        ):
            return cast(str, cast(ast.Constant, node.value).value)
    raise AssertionError(f"{pipeline} declares no TOOL_CONTRACT")


@pytest.mark.security
def test_the_default_allow_list_is_the_current_upstream_contracts():
    pipelines = (
        "sample_frames",
        "detect_objects",
        "caption_image",
        "detect_video_events",
        "transcribe_audio",
    )
    assert config.ACCEPTED_TOOL_CONTRACTS == {_upstream_tool_contract(p) for p in pipelines}


def _upstream_built_bundles() -> list[dict]:
    sampled = frame("frm_1s", 1_000_000_000)
    event = video_event("evt_1", 0, 2_000_000_000)
    return [
        frame_bundle(
            sampled,
            caption_of(sampled["artifact"], "A dog."),
            detect_objects_of(sampled["artifact"], "dog"),
        ),
        event_bundle(
            event,
            caption_of(event["thumbnail"], "A cut."),
            detect_objects_of(event["thumbnail"], "car"),
        ),
        segment_bundle(transcript_segment("segment-0", "hello", "aud_1", 0, 1_000_000_000)),
    ]


@pytest.mark.parametrize("bundle", _upstream_built_bundles(), ids=["frame", "event", "segment"])
def test_a_bundle_built_from_upstream_results_validates_unchanged(bundle):
    validated = TypeAdapter(contracts.Bundle).validate_python(bundle)

    assert validated.model_dump(mode="json", exclude_unset=True) == bundle
