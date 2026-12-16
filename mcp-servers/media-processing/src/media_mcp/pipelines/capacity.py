# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The admission gate every media operation passes before it starts a native pipeline.

It refuses rather than queues: a call that finds every slot taken gets `CAPACITY_EXCEEDED`, which is
retryable because nothing ran. How many slots a server has is deployment configuration, read as
`MEDIA_MCP_MEDIA_CAPACITY`; `docs/using/contract-semantics.md` owns the rule.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from anyio import CapacityLimiter, WouldBlock

#: One active pipeline per server unless the deployment configures more.
DEFAULT_MEDIA_CAPACITY = 1


class CapacityExceeded(RuntimeError):
    pass


class MediaOperationCapacity:
    def __init__(self, total_tokens: int) -> None:
        self._limiter = CapacityLimiter(total_tokens)

    @asynccontextmanager
    async def admit(self) -> AsyncIterator[None]:
        try:
            self._limiter.acquire_nowait()
        except WouldBlock as error:
            raise CapacityExceeded("Media operation capacity is exhausted.") from error
        try:
            yield
        finally:
            self._limiter.release()
