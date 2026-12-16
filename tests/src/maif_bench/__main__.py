# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""``python -m maif_bench report RUN [RUN2] [--out FILE]``: render a run folder, or compare two (2: unreadable)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from maif_bench.report import compare, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m maif_bench")
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("report", help="write RUN/report.md, or compare RUN with RUN2 (a run on each branch)")
    cmd.add_argument("runs", nargs="+", type=Path, metavar="RUN")
    cmd.add_argument("--out", type=Path, help="write the comparison here instead of printing it")
    args = parser.parse_args(argv)
    if len(args.runs) > 2:
        parser.error("give one run folder, or two to compare")
    try:
        if len(args.runs) == 1:
            print(report(args.runs[0]))
        elif args.out:
            args.out.write_text(compare(*args.runs), encoding="utf-8")
        else:
            print(compare(*args.runs))
    except (OSError, ValueError, KeyError) as error:
        print(f"cannot read the run folder: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
