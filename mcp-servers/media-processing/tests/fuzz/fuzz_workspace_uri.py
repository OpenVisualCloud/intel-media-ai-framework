# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Target 1: `parse_workspace_uri`, the one parser both workspace roots share.

The input is the URI's UTF-8 bytes (invalid sequences replaced). It is parsed against both roots.

Allowed: `SourcePolicyError` (a refusal). Findings: any other exception, or an accepted path that
- is not a relative `PurePosixPath` with at least one part;
- has a `.`, `..` or empty part, a backslash, a NUL or another control character;
- escapes the root when joined to it and normalised;
- cannot be addressed again: re-quoting it into a URI does not parse back to the same path.
"""

import posixpath
from pathlib import PurePosixPath
from urllib.parse import quote

import fuzzlib

with fuzzlib.instrument_imports():
    from media_mcp.sources.workspace import ARTIFACT_ROOT, INPUT_ROOT, SourcePolicyError, parse_workspace_uri


# `urlsplit` and `unquote` decide most of what the parser sees, and they were imported long before the
# block above, so instrument everything loaded or the fuzzer is blind to the code that matters.
fuzzlib.instrument_all()

_ROOTS = (INPUT_ROOT, ARTIFACT_ROOT)


def _check(uri: str, root) -> None:
    path = parse_workspace_uri(uri, root)
    text = str(path)
    if not isinstance(path, PurePosixPath) or path.is_absolute() or not path.parts:
        raise fuzzlib.violation("not-relative", repr(text))
    if any(part in {"", ".", ".."} for part in path.parts):
        raise fuzzlib.violation("dot-part", repr(text))
    if "\\" in text:
        raise fuzzlib.violation("backslash", repr(text))
    if "\x00" in text:
        raise fuzzlib.violation("nul-in-path", repr(text))
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in text):
        raise fuzzlib.violation("control-char-in-path", repr(text))
    joined = posixpath.normpath(f"/root/{text}")
    if not joined.startswith("/root/"):
        raise fuzzlib.violation("escapes-root", repr(text))
    again = f"workspace://{root.authority}/{quote(text, safe='/')}"
    try:
        if parse_workspace_uri(again, root) != path:
            raise fuzzlib.violation("not-round-trip", f"{uri!r} -> {text!r} -> {again!r}")
    except SourcePolicyError as exc:
        raise fuzzlib.violation("not-round-trip", f"{uri!r} -> {text!r} refused as {again!r}") from exc


def test_one_input(data: bytes) -> None:
    uri = data.decode("utf-8", errors="replace")
    for root in _ROOTS:
        try:
            _check(uri, root)
        except SourcePolicyError:
            pass


if __name__ == "__main__":
    fuzzlib.main(test_one_input)
