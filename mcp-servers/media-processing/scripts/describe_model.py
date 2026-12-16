#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Command-line front for `acquisition/operator_profiles.py`: describe an operator's own model.

Put the model in the model cache first — one directory holding exactly one `.xml`, its same-stem
`.bin`, and `metadata.yaml` where the export has one — then run this to write the operator profile
document the server installs from `MEDIA_MCP_OPERATOR_PROFILE_ROOT` on its next start. It reaches no
network: sizes and hashes are measured on the host, and the network describes itself in the pinned
image with networking off. This file only parses and dispatches.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import get_args

# The acquisition package is host-side tooling and deliberately lives outside the installed wheel, so
# running this file directly puts `scripts/` on the path but not the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acquisition.operator_profiles import (  # noqa: E402  (import follows the path bootstrap above)
    NOT_STATED,
    OperatorModel,
    describe_model,
)
from media_mcp.configuration import OPERATOR_PROFILE_ROOT  # noqa: E402
from media_mcp.pipelines.models import ImageProfileRole, ModelProfileError  # noqa: E402

#: The decisions no measurement supplies, each recorded as `NOT_STATED` unless the operator says.
_STATED = ("provider", "revision", "license", "license_url", "model_card_url", "precision")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--directory", required=True, help="the model's directory, relative to --cache-root")
    parser.add_argument("--name", required=True, help="lowercase letters, digits and hyphens")
    parser.add_argument("--role", required=True, choices=get_args(ImageProfileRole))
    parser.add_argument("--layout", default="NCHW")
    parser.add_argument("--color-order", default="BGR")
    parser.add_argument("--model-family", help="defaults to --name")
    for decision in _STATED:
        parser.add_argument(f"--{decision.replace('_', '-')}", default=NOT_STATED)
    parser.add_argument("--model-proc", type=Path, help="a DL Streamer model-proc file to record")
    parser.add_argument("--threshold", type=float, help="the detector's confidence floor; 0.5 where unset")
    parser.add_argument(
        "--output-root", type=Path, help=f"where the document is written; defaults to ${OPERATOR_PROFILE_ROOT}"
    )
    arguments = parser.parse_args(argv)
    output_root = arguments.output_root or (
        Path(os.environ[OPERATOR_PROFILE_ROOT]) if os.environ.get(OPERATOR_PROFILE_ROOT) else None
    )
    if output_root is None:
        parser.error(f"name --output-root or set {OPERATOR_PROFILE_ROOT}")
    model = OperatorModel(
        name=arguments.name,
        role=arguments.role,
        model_family=arguments.model_family,
        layout=arguments.layout,
        color_order=arguments.color_order,
        threshold=arguments.threshold,
        model_proc=arguments.model_proc,
        **{decision: getattr(arguments, decision) for decision in _STATED},
    )
    try:
        describe_model(
            model,
            cache_root=arguments.cache_root,
            directory=arguments.directory,
            output_root=output_root,
        )
    except (ModelProfileError, OSError, RuntimeError, ValueError) as error:
        print(f"describe-model: {error}", file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
