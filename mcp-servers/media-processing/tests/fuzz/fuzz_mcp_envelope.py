# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Target 3a: the protocol-version guard's view of a request body, in `media_mcp.mcp.http`.

`carries_modern_envelope` and `request_id` run on every POST to `/mcp` that lacks the protocol
header, before the SDK sees the body. Their contract is total: any bytes up to the 4 MiB body
limit give an answer, and a malformed body "claims nothing".

Input: the raw body. The first byte, when present, picks a shape that is hard to reach by mutation
(deep nesting, a batch, a huge number) and is followed by the fuzzed payload.

Allowed: nothing. Findings: any exception, or a `request_id` that is not `None`, a `str` or an `int`.
"""

import fuzzlib

with fuzzlib.instrument_imports():
    from media_mcp.mcp.http import carries_modern_envelope, request_id


fuzzlib.instrument_all()

_BODY_LIMIT = 4 * 1024 * 1024


def _shaped(data: bytes) -> bytes:
    if not data:
        return data
    mode, rest = data[0] % 8, data[1:]
    if mode == 0:  # deep nesting of the payload's own brackets
        depth = min(len(rest) * 4096, _BODY_LIMIT // 2)
        return b"[" * depth + rest + b"]" * depth
    if mode == 1:  # deep object nesting inside params, where the guard looks
        depth = min(len(rest) * 4096, _BODY_LIMIT // 8)
        return b'{"params":' + b'{"_meta":' * depth + rest + b"}" * depth + b"}"
    if mode == 2:  # a batch of the payload
        return b"[" + b",".join([rest or b"{}"] * min(64, len(rest) + 1)) + b"]"
    if mode == 3:  # a long number as the id
        return b'{"jsonrpc":"2.0","id":' + b"9" * min(len(rest) * 1000, 100_000) + b"}"
    return rest


def test_one_input(data: bytes) -> None:
    body = _shaped(data)[:_BODY_LIMIT]
    carries_modern_envelope(body)
    identifier = request_id(body)
    if identifier is not None and (isinstance(identifier, bool) or not isinstance(identifier, (str, int))):
        raise fuzzlib.violation("request-id-type", type(identifier).__name__)


if __name__ == "__main__":
    fuzzlib.main(test_one_input)
