# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The vision engine: seconds per image on 8 nonce images, then the caption checklist's 30 frames, one request
each (caption accuracy)."""

from __future__ import annotations

import itertools

import pytest

from maif_bench import assert_valid, measure, media
from maif_bench.clients import caption_request, caption_text, nonce_image, nonces, vision_request
from maif_bench.results import Run
from maif_bench.stack import Engine

VISION_REQUESTS = 8
IDS = nonces()


@pytest.fixture(scope="module", name="vision")
def vision_fixture(run: Run) -> Engine:
    run.require("florence-metrics")  # W2 cannot see the engine without it
    target = run.engine("vision")
    vision_request(target, next(IDS), nonce_image(next(IDS)))  # warm-up, outside every block
    return target


def test_vision(run: Run, vision: Engine) -> None:
    images = [(n, nonce_image(n)) for n in itertools.islice(IDS, VISION_REQUESTS)]  # built outside the block
    with measure("vision", run, case="vision", engines={"vision": "counted"}, unit="image") as m:
        for nonce, png in images:
            out = m.sent("vision", vision_request(vision, nonce, png))
            m.deliver(1 if out.ok else 0)
    assert_valid(m.record)


def test_vision_checklist(run: Run, vision: Engine) -> None:
    run.require("deterministic")  # caption accuracy is comparable only at temperature 0
    frames = media.caption_frames()
    with measure("vision.checklist", run, case="vision", engines={"vision": "counted"}, unit="image") as m:
        captions = {}
        for frame, path in sorted(frames.items()):
            out = m.sent("vision", caption_request(vision, path.read_bytes()))
            captions[frame] = caption_text(out)
            m.deliver(1 if out.ok else 0)
        m.data["captions"] = captions
    assert_valid(m.record)
