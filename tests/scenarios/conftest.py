"""Load the MAIF plugin for every scenario suite under tests/scenarios/ (e2e today; api, integration, ... later)."""

from __future__ import annotations

pytest_plugins = ["maif_tests.plugin"]
