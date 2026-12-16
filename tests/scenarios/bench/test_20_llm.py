# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The LLM engine: time to first token on 8k-token prompts (prefill) and time per output token (decode)."""

from __future__ import annotations

import pytest

from maif_bench import assert_valid, measure
from maif_bench.clients import complete, nonces, token_prompt
from maif_bench.results import Run
from maif_bench.stack import Engine

PROMPT_TOKENS, SHORT_PROMPT, DECODE_TOKENS = 8192, 128, 256
PREFILL_REQUESTS, DECODE_REQUESTS = 5, 3
IDS = nonces()  # unique leading tokens: no prefix-cache hit


@pytest.fixture(scope="module", name="llm")
def llm_fixture(run: Run) -> Engine:
    target = run.engine("llm")
    complete(target, token_prompt(next(IDS), SHORT_PROMPT), 8)  # warm-up, outside every block
    return target


def _block(run: Run, llm: Engine, name: str, count: int, prompt: int, max_tokens: int) -> None:
    with measure(name, run, case="llm", engines={"llm": "counted"}, unit="token") as m:
        for _ in range(count):
            out = m.sent("llm", complete(llm, token_prompt(next(IDS), prompt), max_tokens))
            if out.ok:
                m.deliver(out.prompt_tokens if max_tokens == 1 else out.generation_tokens)
    assert_valid(m.record)


def test_llm_prefill(run: Run, llm: Engine) -> None:
    prompt = min(PROMPT_TOKENS, (llm.max_model_len or PROMPT_TOKENS + 1) - 1)
    _block(run, llm, "llm.prefill", PREFILL_REQUESTS, prompt, 1)


def test_llm_decode(run: Run, llm: Engine) -> None:
    _block(run, llm, "llm.decode", DECODE_REQUESTS, SHORT_PROMPT, DECODE_TOKENS)
