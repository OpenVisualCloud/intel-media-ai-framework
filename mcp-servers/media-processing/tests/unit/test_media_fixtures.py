# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest

MEDIA_ROOT = Path(__file__).parents[1] / "media"
DESCRIPTORS = sorted(MEDIA_ROOT.glob("*.json"))


def _descriptor_ids() -> list[str]:
    return [path.stem for path in DESCRIPTORS]


def test_media_fixture_directory_is_described() -> None:
    assert DESCRIPTORS, f"no fixture descriptors found under {MEDIA_ROOT}"

    described = {json.loads(path.read_text(encoding="utf-8"))["file"] for path in DESCRIPTORS}
    present = {path.name for path in MEDIA_ROOT.glob("*.mp4")}

    assert present - described == set(), "media fixture without a descriptor"
    assert described - present == set(), "descriptor without its media fixture"


@pytest.mark.parametrize("descriptor_path", DESCRIPTORS, ids=_descriptor_ids())
def test_media_fixture_matches_its_descriptor_checksum_and_size(
    descriptor_path: Path,
) -> None:
    descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    media_bytes = (MEDIA_ROOT / descriptor["file"]).read_bytes()

    assert len(media_bytes) == descriptor["size_bytes"]
    assert hashlib.sha256(media_bytes).hexdigest() == descriptor["sha256"]
