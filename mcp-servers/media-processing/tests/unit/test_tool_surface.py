# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Flattening one advertised schema into the rows a reader sees.

The generated tool block in `docs/using/tool-api.md` is only as truthful as this walk. Every
indirection below appears in a real advertised schema — a `$ref` into `$defs`, a nullable `anyOf`
around one, an array of objects, a `const` — and each one that flattened wrongly would put a wrong
type or a missing field in front of a consuming team.
"""

from publication.tool_surface import NO_DEFAULT, flatten

# Modelled on `sample_frames`: a request object whose interesting fields are one level down, and a
# `data` payload whose interesting fields are two, inside an array of objects.
SCHEMA = {
    "$defs": {
        "Options": {
            "type": "object",
            "properties": {
                "interval_ns": {
                    "type": "integer",
                    "exclusiveMinimum": 0,
                    "description": "Gap between sampled moments, in nanoseconds.",
                },
                "stream_index": {"type": "integer", "default": 0},
            },
            "required": ["interval_ns"],
        },
        "Range": {
            "type": "object",
            "description": "A half-open span of the source's own timeline.",
            "properties": {"start_ns": {"type": "integer", "minimum": 0}},
            "required": ["start_ns"],
        },
        "Frame": {
            "type": "object",
            "properties": {
                "frame_id": {"type": "string"},
                "source_pts_ns": {"type": "integer", "description": "When it really landed."},
            },
            "required": ["frame_id", "source_pts_ns"],
        },
    },
    "type": "object",
    "properties": {
        "options": {"$ref": "#/$defs/Options"},
        "range": {"anyOf": [{"$ref": "#/$defs/Range"}, {"type": "null"}], "default": None},
        "frames": {"type": "array", "items": {"$ref": "#/$defs/Frame"}},
        "quality_profile": {"const": "balanced", "default": "balanced"},
        "warnings": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["options", "range", "frames"],
}


def _rows(depth: int) -> dict[str, tuple[str, bool, object, str]]:
    return {
        field.path: (field.type_name, field.required, field.default, field.description)
        for field in flatten(SCHEMA, depth=depth)
    }


def test_the_walk_reports_declaration_order_and_never_sorts() -> None:
    """Pydantic emits fields in declaration order, and that is the order a caller reads them in.

    Alphabetical would put `execution` before `source`, which inverts the order of the sentence a
    request actually is.
    """
    paths = [path for path in _rows(1) if "." not in path]

    assert paths == ["options", "range", "frames", "quality_profile", "warnings"]


def test_a_ref_is_followed_into_defs() -> None:
    """`options` carries no type of its own; everything a caller needs is behind the `$ref`."""
    rows = _rows(2)

    assert rows["options"][0] == "object"
    assert rows["options.interval_ns"] == (
        "integer",
        True,
        NO_DEFAULT,
        "Gap between sampled moments, in nanoseconds.",
    )
    assert rows["options.stream_index"] == ("integer", False, 0, "")


def test_a_nullable_union_reports_the_real_type_and_its_description() -> None:
    """A field the SDK renders as `anyOf: [$ref, null]` is one optional object, not a union of two.

    Reported as the referenced type with `| null`, because a consumer must handle the null and
    naming only the object would hide it.
    """
    rows = _rows(2)

    assert rows["range"][0] == "object | null"
    assert rows["range"][2] is None
    assert rows["range"][3] == "A half-open span of the source's own timeline."
    assert rows["range.start_ns"][0] == "integer"


def test_an_array_of_objects_expands_through_its_item() -> None:
    """`frames[].source_pts_ns` is the field the embedding question was actually about."""
    rows = _rows(2)

    assert rows["frames"][0] == "object[]"
    assert rows["frames[].frame_id"] == ("string", True, NO_DEFAULT, "")
    assert rows["frames[].source_pts_ns"][3] == "When it really landed."


def test_an_array_item_does_not_consume_a_level() -> None:
    """`[]` is the same level repeated, not one a caller navigates.

    Charging the array a level is what would leave a result section naming `data.frames` and never
    the fields inside it — which is the whole question a consumer of these artifacts arrives with.
    """
    assert "frames[].source_pts_ns" in _rows(1)
    # A named object *inside* the item still costs a level, so the walk stays bounded.
    assert "frames[].frame_id" in _rows(1)


def test_a_scalar_array_stops_at_itself() -> None:
    assert _rows(2)["warnings"][0] == "string[]"
    assert "warnings[]" not in _rows(2)


def test_a_const_reports_its_fixed_value_as_the_type() -> None:
    """A one-value field is noise a reader must be able to dismiss at a glance."""
    assert _rows(1)["quality_profile"] == ('"balanced"', False, "balanced", "")


def test_depth_stops_the_walk() -> None:
    """Without a bound the walk would emit every leaf of a result envelope — ten thousand lines."""
    assert "options.interval_ns" not in _rows(1)
    assert "range.start_ns" not in _rows(1)
