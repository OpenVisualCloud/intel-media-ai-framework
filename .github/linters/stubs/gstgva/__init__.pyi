# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Minimal stub for DL Streamer's Python bindings, which only the DL Streamer image provides: enough for pyright
# to resolve `import gstgva` and its submodules. Everything in them is typed as Any.
from typing import Any

def __getattr__(name: str) -> Any: ...
