# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`example-cooccurrence`: the smallest complete analysis profile, over a model that already ships.

Read [Installing an Analysis Profile](../../docs/using/analysis-profiles.md) alongside this package;
it explains what each piece is for and this is the executable half of it. Three files, one per
concern, which is the split any profile package wants:

- `reducer.py` is the pure decision — observed frames in, events out, no I/O and no model.
- `profile.py` binds a verified model to that decision and satisfies `AnalysisProfile`.
- `__main__.py` is the composition root, because production code never imports a profile package.

**What it detects is deliberately trivial**: two chosen object classes present in the same analysed
frame, debounced. It is a template for the wiring, not a detector anybody should ship. A real
profile's value is almost entirely in its reducer, and a real reducer is a great deal longer than
this one — expect to spend your effort there rather than on any of the plumbing here.
"""
