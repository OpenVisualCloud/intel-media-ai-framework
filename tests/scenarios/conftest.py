# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Load the MAIF plugin for every scenario suite under tests/scenarios/ (e2e today; api, integration, ... later)."""

from __future__ import annotations

pytest_plugins = ["maif_tests.plugin"]
