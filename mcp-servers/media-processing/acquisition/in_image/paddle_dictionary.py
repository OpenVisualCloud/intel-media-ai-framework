# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Read `PostProcess.character_dict` from a PaddleOCR `inference.yml`, without PyYAML.

Runs inside the pinned image, which has no PyYAML, and on the host, where the unit layer proves it.
Standard library only, and importable by file name, because the container mounts this directory and
runs the derivation beside it rather than installing this repository.

The block is the file's last key, one `  - <scalar>` line per entry, and the scalars are plain or
single-quoted in PyYAML's dump style (`''` escapes `'`). Anything else raises: a dictionary read
wrongly shifts every gathered column and yields a network that reads confidently wrong digits, so a
format change has to fail loudly rather than be parsed generously. Moved from a measurement
spike's `yml_dict.py`, unchanged in what it accepts.
"""

import json
import sys

DICTIONARY_KEY = "  character_dict:"
ENTRY_PREFIX = "  - "


def character_dict(path: str) -> list[str]:
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().split("\n")
    start = lines.index(DICTIONARY_KEY) + 1
    entries = []
    for line in lines[start:]:
        if line == "":
            continue
        if not line.startswith(ENTRY_PREFIX):
            raise ValueError(f"unexpected line after character_dict: {line[:40]!r}")
        entries.append(_scalar(line[len(ENTRY_PREFIX) :]))
    return entries


def _scalar(value: str) -> str:
    if value.startswith("'"):
        if not value.endswith("'") or len(value) < 2:
            raise ValueError(f"bad single-quoted scalar {value!r}")
        return value[1:-1].replace("''", "'")
    if value.startswith('"') or value in ("", "~", "null"):
        raise ValueError(f"unsupported scalar {value!r}")
    return value


if __name__ == "__main__":
    dictionary = character_dict(sys.argv[1])
    print(json.dumps({"n": len(dictionary), "digit_index": [dictionary.index(str(i)) for i in range(10)]}))
