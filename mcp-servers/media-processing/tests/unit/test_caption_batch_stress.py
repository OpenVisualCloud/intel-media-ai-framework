# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Randomized batches against the rules a caption batch must keep, whatever the timing.

Each case is a batch of frames whose replies are scripted at random: fast or slow answers, answers that never
come, per-image endpoint failures, request timeouts, and broken connections, under random concurrency and a
short budget. Every case must keep the same promises:

- one entry per submitted image, in submitted order;
- every description that arrived before the outcome was decided is kept;
- the first terminal event in submitted order decides: a broken connection there fails the call, the deadline
  there makes the batch partial;
- the batch ends within its budget, never hangs.

Seeds are fixed, so a failure names its seed and reproduces.
"""

import random

import anyio
import httpx2
import pytest
from tests.unit.test_caption_batch import _context, _frame_name, _frames, _Gateway, _payload, _reply
from tests.unit.virtual_clock import BACKEND

from media_mcp.contracts.caption import CaptionImageRequest
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.inference.client import HttpInferenceClient
from media_mcp.inference.endpoint import InferenceEndpoint
from media_mcp.pipelines.caption_image import CaptionDependencies, CaptionImageService

#: How each image may answer: (delay in seconds, outcome).
OUTCOMES = ["ok", "ok", "ok", "slow", "never", "rate_limited", "timeout", "broken"]
CASES = 120
#: The budget also pays for leasing and checking the frames before the first model call. On a loaded CI runner
#: that took close to a second, which a 1 s budget could not absorb: the batch then rightly ran out of time,
#: but the rules below assume the scripted replies decide it. 3 s leaves over 2 s for that setup.
BUDGET_SECONDS = 3


class _RandomGateway(_Gateway):
    def __init__(self, *, concurrency: int, script: dict[str, str]) -> None:
        super().__init__()
        self.concurrency = concurrency
        self.script = script
        self.answered: set[str] = set()

    def dependencies(self) -> CaptionDependencies:
        return CaptionDependencies(endpoint=self.endpoint, open_client=self.open_client, concurrency=self.concurrency)

    def open_client(self, endpoint: InferenceEndpoint) -> HttpInferenceClient:
        async def answer(request: httpx2.Request) -> httpx2.Response:
            name = _frame_name(request)
            outcome = self.script[name]
            # Eight slow answers in a row still leave over half the budget, so only "never" can run it out.
            await anyio.sleep({"ok": 0.005, "slow": 0.03, "never": 3600}.get(outcome, 0.0))
            if outcome == "timeout":
                raise httpx2.ReadTimeout("the read timed out", request=request)
            if outcome == "broken":
                raise ConnectionResetError("the connection broke")
            if outcome == "rate_limited":
                return httpx2.Response(429, json={"error": "slow down"})
            self.answered.add(name)
            return httpx2.Response(200, json=_reply(f"The frame {name}."))

        return HttpInferenceClient(endpoint, transport=httpx2.MockTransport(answer))


def _expected_decider(outcomes: list[str]) -> str:
    """What decides the batch in submitted order: 'broken', 'deadline', or 'none'.

    A frame that never answers is the deadline; a broken connection fails the call. Everything else is a
    per-image result that decides nothing.
    """
    for outcome in outcomes:
        if outcome == "never":
            return "deadline"
        if outcome == "broken":
            return "broken"
    return "none"


@pytest.fixture
def anyio_backend():
    """A virtual clock: no deadline here can be missed because the host paused the process."""
    return BACKEND


@pytest.mark.parametrize("seed", range(CASES))
@pytest.mark.anyio
async def test_a_random_batch_keeps_the_rules(tmp_path, seed: int) -> None:
    rng = random.Random(seed)
    count = rng.randint(1, 8)
    concurrency = rng.randint(1, 4)
    context = _context(tmp_path)
    frames = await _frames(context, count)
    outcomes = [rng.choice(OUTCOMES) for _ in range(count)]
    names = [f"af_frame_00{index:02d}" for index in range(count)]
    gateway = _RandomGateway(concurrency=concurrency, script=dict(zip(names, outcomes, strict=True)))
    service = CaptionImageService(
        execution_context=context,
        caption=gateway.dependencies(),
        idempotency_repository=InMemoryIdempotencyRepository(),
    )
    request = CaptionImageRequest.model_validate(
        {
            "workspace_id": context.workspace_handle.workspace_id,
            **_payload(*frames),
            "execution": {"timeout_seconds": BUDGET_SECONDS},
        }
    )

    started = anyio.current_time()
    with anyio.fail_after(BUDGET_SECONDS + 5):
        result = await service.caption(request)
    elapsed = anyio.current_time() - started

    where = f"seed {seed}: {outcomes} at concurrency {concurrency} gave {result.status}"
    assert elapsed < BUDGET_SECONDS + 1, f"{where}, after {elapsed:.2f} s"
    decider = _expected_decider(outcomes)
    if decider == "broken":
        assert result.status == "error", where
        assert result.data is None, where
        return
    if result.status == "error":
        # Nothing was described: allowed only when no image answered before the outcome was decided.
        assert result.data is None, where
        first_stop = next((i for i, o in enumerate(outcomes) if o == "never"), count)
        assert not any(outcomes[i] in ("ok", "slow") for i in range(first_stop)), where
        return
    assert result.data is not None, where
    observations = result.data.observations
    assert len(observations) == count, where
    for index, (outcome, entry) in enumerate(zip(outcomes, observations, strict=True)):
        if outcome in ("rate_limited", "timeout", "never", "broken"):
            assert entry.status == "error", f"{where}: image {index} ({outcome}) is {entry.status}"
        if outcome in ("ok", "slow") and decider == "none":
            assert entry.status == "ok", f"{where}: image {index} answered but is {entry.status}"
    # Every description that arrived before the first 'never' is kept: nothing paid for is dropped.
    first_never = next((i for i, o in enumerate(outcomes) if o == "never"), count)
    for index in range(first_never):
        if outcomes[index] in ("ok", "slow"):
            assert observations[index].status == "ok", f"{where}: image {index} answered in time but was dropped"
    if decider == "deadline":
        assert result.error is not None and result.error.code in ("DEADLINE_EXCEEDED", "EXTERNAL_RATE_LIMITED"), where
