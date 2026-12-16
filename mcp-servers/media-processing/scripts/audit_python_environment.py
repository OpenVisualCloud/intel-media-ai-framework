# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import sys
import sysconfig
from os import PathLike
from pathlib import Path
from typing import cast

from packaging.markers import Marker
from packaging.utils import canonicalize_name


def _applicable_requirements(path: Path) -> dict[str, str]:
    requirements: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line[0].isspace() or "==" not in line:
            continue
        requirement, _, marker_text = line.removesuffix(" \\").partition(" ; ")
        name, version = requirement.split("==", maxsplit=1)
        if not marker_text or Marker(marker_text).evaluate():
            requirements[canonicalize_name(name)] = version
    return requirements


def _venv_site_packages() -> Path:
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Python is not running from a virtual environment")

    configuration = Path(sys.prefix, "pyvenv.cfg").read_text(encoding="utf-8")
    normalized_configuration = configuration.lower().replace(" ", "")
    if "include-system-site-packages=false" not in normalized_configuration:
        raise RuntimeError("virtual environment exposes system site packages")

    return Path(sysconfig.get_paths()["purelib"]).resolve()


def _installed_distributions(site_packages: Path) -> dict[str, str]:
    installed: dict[str, str] = {}
    for distribution in importlib.metadata.distributions(path=[str(site_packages)]):
        name = distribution.metadata.get("Name")
        if name:
            installed[canonicalize_name(name)] = distribution.version
    return installed


def _assert_module_origin(module_name: str, site_packages: Path) -> None:
    specification = importlib.util.find_spec(module_name)
    if specification is None or specification.origin is None:
        raise RuntimeError(f"cannot locate required module {module_name}")
    origin = Path(specification.origin).resolve()
    if not origin.is_relative_to(site_packages):
        raise RuntimeError(f"{module_name} resolves outside the virtual environment")


def audit(requirements_path: Path, *, check_gi: bool) -> None:
    site_packages = _venv_site_packages()
    expected = _applicable_requirements(requirements_path)
    installed = _installed_distributions(site_packages)

    mismatches = [
        f"{name}=={version} (installed: {installed.get(name, 'missing')})"
        for name, version in sorted(expected.items())
        if installed.get(name) != version
    ]
    if mismatches:
        raise RuntimeError("deployment distribution mismatch: " + ", ".join(mismatches))

    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if not name or canonicalize_name(name) not in expected:
            continue
        origin = Path(cast("PathLike[str]", distribution.locate_file(""))).resolve()
        if not origin.is_relative_to(site_packages):
            raise RuntimeError(f"{name} metadata resolves outside the virtual environment")

    _assert_module_origin("attrs", site_packages)
    _assert_module_origin("idna", site_packages)
    _assert_module_origin("numpy", site_packages)

    if check_gi:
        gi_bridge = site_packages / "gi"
        if not gi_bridge.is_symlink():
            raise RuntimeError("GI must be exposed through the virtual environment bridge")
        # pylint: disable=import-outside-toplevel  # the bindings are needed only for this check
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)

    print(f"audited {len(expected)} deployment distributions in {site_packages}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--skip-gi-check", action="store_true")
    arguments = parser.parse_args()
    audit(arguments.requirements, check_gi=not arguments.skip_gi_check)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
