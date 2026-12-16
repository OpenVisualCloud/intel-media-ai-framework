# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""clients: the product calls whose result shape the benchmarks rely on."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, cast

import pytest

from maif_bench import clients


def test_audio_pieces_reads_the_artifacts_beside_data_as_extract_audio_returns_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """media-processing's ExtractAudioResult keeps ``artifacts`` at the top level, next to ``data``."""
    wav = b"RIFF....WAVEfmt "
    (tmp_path / "artifacts/audio").mkdir(parents=True)
    (tmp_path / "artifacts/audio/a1.wav").write_bytes(wav)
    result = {
        "status": "succeeded", "data": {"stream_index": 0, "pieces": 1},
        "artifacts": [{"uri": "workspace://artifacts/audio/a1.wav", "media_type": "audio/wav",
                       "sha256": "sha256:" + hashlib.sha256(wav).hexdigest()}],
    }  # fmt: skip
    monkeypatch.setattr(clients, "call_ok", lambda mp, tool, args: result)
    assert clients.audio_pieces(cast(Any, None), tmp_path, "workspace://inputs/x.mp4", "0" * 64) == [("a1.wav", wav)]


class _SlowClient:
    """An httpx-like client whose construction is slow (OpenSSL 3.0 loads its CA bundle per client: ~13 ms)."""

    def __init__(self, *_: Any, **__: Any) -> None:
        time.sleep(0.05)

    def __enter__(self) -> _SlowClient:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def post(self, *_: Any, **__: Any) -> Any:
        return type("R", (), {"status_code": 200, "json": lambda self: {"usage": {"prompt_tokens": 3}}})()


def test_a_request_is_timed_from_after_its_client_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    """The client library's setup cost depends on the host's OpenSSL, not on the engine: it is not latency."""
    monkeypatch.setattr(clients, "http", _SlowClient)
    target = cast(Any, type("T", (), {"base_url": "http://x", "model": "m"})())
    out = clients.post(target, "/v1/embeddings", json={})
    assert out.last_byte_s is not None and out.last_byte_s - out.sent_s < 0.04
