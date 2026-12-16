# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Minimal stub for PyGObject, which the DL Streamer image provides and PyPI cannot: enough for pyright to
# resolve `import gi` and `gi.require_version(...)`. The bindings themselves are typed as Any.
def require_version(namespace: str, version: str) -> None: ...
