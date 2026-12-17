#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Command-line front for `acquisition/`: prepare the model profiles, or verify what is installed.

Two modes with **opposite network postures**, which is why they are two branches here and share
nothing beyond the cache root: preparation is the one command allowed to reach the network, and
verification may never. Every option belongs to exactly one of them, because a flag that one mode
honours and the other silently ignores is how an operator gets refused over a profile they never
asked about.

`acquisition/__init__.py` describes the phases. This file only parses and dispatches.
"""

import argparse
import sys
from pathlib import Path

# The acquisition package is host-side tooling and deliberately lives outside the installed wheel, so
# running this file directly puts `scripts/` on the path but not the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acquisition.preparation import prepare  # noqa: E402  (import follows the path bootstrap above)
from acquisition.recipes import (  # noqa: E402  (import follows the path bootstrap above)
    DEFAULT_SELECTION,
    ROOT,
    select_recipes,
)
from acquisition.verification import (  # noqa: E402  (import follows the path bootstrap above)
    installed_profile_ids,
    verify_installed,
)

DEFAULT_BUILD_ROOT = ROOT / ".model-build"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--models",
        help=(
            "comma-separated profile identifiers or bundle names from models/recipes/; "
            f"preparation only, and it defaults to the {DEFAULT_SELECTION} bundle"
        ),
    )
    parser.add_argument("--build-root", type=Path, default=DEFAULT_BUILD_ROOT)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--skip-installed",
        action="store_true",
        help=(
            "leave a profile that is already installed, at its recorded sizes, as it is; its hashes are "
            "checked by --verify-only and by the server on every load"
        ),
    )
    arguments = parser.parse_args(argv)
    if arguments.verify_only and arguments.skip_installed:
        parser.error("--skip-installed applies to preparation; --verify-only verifies every installed profile")
    if arguments.verify_only:
        if arguments.models is not None:
            # Refused rather than honoured: verification is total by design, so a scoped request
            # cannot be answered in this mode, and quietly ignoring it is what let an operator who
            # named one profile be refused over a different one.
            parser.error(
                "--models cannot scope --verify-only: verification covers every committed profile, "
                "and a missing prerequisite of a containerised suite has to fail here whether or "
                "not it was named"
            )
        verify_installed(arguments.output_root)
        return
    installed = installed_profile_ids(arguments.output_root) if arguments.skip_installed else set()
    for recipe in select_recipes(arguments.models or DEFAULT_SELECTION):
        if recipe.profile_id in installed:
            print(f"already installed {recipe.profile_id}")
            continue
        prepare(
            recipe,
            cache_root=arguments.output_root,
            build_root=arguments.build_root,
        )


if __name__ == "__main__":
    main()
