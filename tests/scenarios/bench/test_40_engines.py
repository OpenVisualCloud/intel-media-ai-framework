# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The speech, embedding and reranking engines: audio seconds per second over the product's 30 s audio pieces
of the clip, and the median request time of 20 embeddings and 20 reranks."""

from __future__ import annotations

import pytest

from maif_bench import assert_valid, measure, media
from maif_bench.clients import (
    ASR_PIECE_S,
    audio_pieces,
    nonces,
    post,
    rerank_body,
    text_for,
    transcribe,
    wav_seconds,
)  # fmt: skip
from maif_bench.results import Run

EMBED_REQUESTS, RERANK_REQUESTS, RERANK_DOCUMENTS = 20, 20, 4
IDS = nonces()


def test_asr(run: Run, staged: media.Staged, reference) -> None:  # noqa: ANN001  # the WER reference fixture
    target = run.engine("asr")
    workspace = run.endpoints.config.workspace_inputs.parent
    pieces = audio_pieces(run.mcp("media-processing"), workspace, staged.uri, staged.sha256)
    if any(wav_seconds(data) > ASR_PIECE_S + 0.01 for _, data in pieces):
        pytest.fail("an ASR piece is longer than 30 s: Whisper would split it into several requests")
    transcribe(target, *pieces[0])  # warm-up
    with measure("asr", run, case="asr", engines={"asr": "counted"}, unit="audio-s") as m:
        texts = []
        for name, data in pieces:
            out = m.sent("asr", transcribe(target, name, data))
            texts.append(str((out.body or {}).get("text") or "") if out.ok else "")
            m.deliver(wav_seconds(data) if out.ok else 0.0)
        m.data["transcripts"] = texts
    assert_valid(m.record)


def test_embed(run: Run) -> None:
    target = run.engine("embed")
    post(target, "/v1/embeddings", json={"model": target.model, "input": text_for(next(IDS))})  # warm-up
    with measure("embed", run, case="embed", engines={"embed": "counted"}, unit="query") as m:
        for _ in range(EMBED_REQUESTS):
            body = {"model": target.model, "input": text_for(next(IDS))}
            out = m.sent("embed", post(target, "/v1/embeddings", finished_reason="stop", json=body))
            m.deliver(1 if out.ok else 0)
    assert_valid(m.record)


def test_rerank(run: Run) -> None:
    target = run.engine("rerank")
    post(target, "/v1/rerank", json=rerank_body(target, next(IDS), RERANK_DOCUMENTS))  # warm-up
    with measure("rerank", run, case="rerank", engines={"rerank": "counted"}, unit="query") as m:
        for _ in range(RERANK_REQUESTS):
            body = rerank_body(target, next(IDS), RERANK_DOCUMENTS)
            out = post(target, "/v1/rerank", finished_reason="stop", json=body)
            m.sent("rerank", out, engine_requests=RERANK_DOCUMENTS)  # vLLM counts one request per document
            m.deliver(1 if out.ok else 0)
    assert_valid(m.record)
