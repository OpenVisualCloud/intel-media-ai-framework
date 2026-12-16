# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The stack at rest for 30 s: the host and stack check, and the idle baseline of the other cases."""

from __future__ import annotations

import time

from maif_bench import assert_valid, measure
from maif_bench.results import Run

IDLE_S = 30.0


def test_idle(run: Run) -> None:
    with measure("idle", run, case="idle", units=IDLE_S, unit="s") as m:
        time.sleep(IDLE_S)
        m.deliver(IDLE_S)
    assert_valid(m.record)
