# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""maif_bench: measured blocks on an installed Media AI Framework stack, built on maif_tests.

It never imports pytest, so the same calls work from a script or a notebook. The benchmarks themselves are the
pytest files in scenarios/bench/; ``python -m maif_bench report RUN [RUN2]`` renders or compares run folders.
"""

from maif_bench.checks import assert_valid
from maif_bench.measure import measure
from maif_bench.results import Missing, Refused, open_run

__all__ = ["Missing", "Refused", "assert_valid", "measure", "open_run"]
