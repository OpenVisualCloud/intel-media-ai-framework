import ast
import fnmatch
import re

# The checks here run this repository's own make targets and scripts, with fixed arguments.
import subprocess  # nosec B404
import sys
import tomllib
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).parents[2]
#: The image recipe sits in `deploy/` beside the rest of the deployment, while the build context stays
#: the server root — `make image` passes `--file deploy/Dockerfile .`, and `.dockerignore` at the context
#: root is what keeps the model cache out of the upload.
DOCKERFILE = REPOSITORY_ROOT / "deploy" / "Dockerfile"

# Repository roots that are deliberately not runtime code: host-side acquisition tooling, worked
# examples, generated documents, and the build-time registry that generates them. Each is a deliverable
# or a tool, none may reach a wheel or image consumer, and none may be imported by production code.
#
# `examples/` is here for the same reason `publication/` is: neither may be *imported* by `media_mcp`
# and neither may be copied into the image. `serve-example-http` bind-mounts it read-only at
# run time, which is not the image.
#
# `schemas/` used to be a fifth entry and is not one any more: the published documents moved to
# `contracts/media-mcp/` at the monorepo root, outside this server's tree and outside the image build
# context entirely, so no COPY here can reach them and the existence check below would fail on the name.
NON_SHIPPED_ROOTS = frozenset({"acquisition", "examples", "publication"})


def test_production_package_and_image_exclude_example_and_build_time_code() -> None:
    # A root that no longer exists cannot be excluded from anything, so the exclusions below would
    # pass vacuously after a rename or after a root moved back under `src/`.
    missing = sorted(root for root in NON_SHIPPED_ROOTS if not (REPOSITORY_ROOT / root).is_dir())
    assert not missing, missing

    production_root = REPOSITORY_ROOT / "src" / "media_mcp"

    # The schema-publication registry is build-time tooling: it declares what `make export-schemas`
    # writes. Inside the shipped package it would be dead weight in every consumer's install.
    assert not (production_root / "publication.py").exists(), (
        "the schema-publication registry belongs in the non-shipped `publication/` root"
    )

    for path in production_root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported_roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_roots.update(name.name.partition(".")[0] for name in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported_roots.add(node.module.partition(".")[0])
        # A production import of a non-shipped root would drag it back into the wheel, or break at
        # runtime because it is not there.
        assert not imported_roots & NON_SHIPPED_ROOTS, path.relative_to(REPOSITORY_ROOT)

    pyproject = tomllib.loads((REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    wheel_packages = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    assert wheel_packages == ["src/media_mcp"]
    # The equality pins today's value; this states the property that must survive any change to it,
    # by first path segment, as the Dockerfile check below does.
    packaged = {package.rstrip("/").split("/", 1)[0] for package in wheel_packages}
    assert not packaged & NON_SHIPPED_ROOTS, sorted(packaged)

    # Parse the copied source set rather than matching a string: `COPY examples /app/examples`
    # and `COPY . /app` both pass a substring check while breaking the property it names.
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    # Compare the first path segment: `COPY examples/cooccurrence/ ./examples/cooccurrence/` would
    # otherwise yield `examples/cooccurrence`, which is not the excluded name while still shipping it.
    copied = {
        source.rstrip("/").split("/", 1)[0]
        for line in dockerfile.splitlines()
        if line.startswith("COPY ")
        for source in line.split()[1:-1]
    }
    assert copied, "no COPY directives were parsed; the Dockerfile form changed"
    assert not copied & (NON_SHIPPED_ROOTS | {"."}), sorted(copied)


def test_python_dependencies_are_locked_and_installed_from_hashed_offline_cache() -> None:
    lock_path = REPOSITORY_ROOT / "uv.lock"
    manifest_path = REPOSITORY_ROOT / "requirements-deploy.txt"

    assert lock_path.is_file()
    assert manifest_path.is_file()
    assert "--hash=sha256:" in manifest_path.read_text(encoding="utf-8")

    pyproject = tomllib.loads((REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert any(dependency.startswith("anyio") for dependency in pyproject["project"]["dependencies"])
    assert "numpy==2.2.0" in pyproject["project"]["dependencies"]

    makefile = (REPOSITORY_ROOT / "Makefile").read_text(encoding="utf-8")
    assert "$(UV) lock --check" in makefile
    assert "pip download --require-hashes" in makefile
    # That the wheelhouse is replaced rather than accumulated, and only by a download that finished, is
    # proved by running the target — `test_preparation_publishes_only_a_download_that_finished` below.
    # A string assertion here could not tell the two orderings apart.

    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    assert "--no-index" in dockerfile
    assert "--find-links=/wheels" in dockerfile
    assert "--require-hashes" in dockerfile
    assert dockerfile.count("pip install") == 1
    assert 'PYTHONPATH="/app/src:/opt/intel/dlstreamer/' in dockerfile


#: The OpenCV wheel `track_objects` uses for camera motion and torso colour.
OPENCV_REQUIREMENT = "opencv-python-headless==4.13.0.92"


def test_opencv_is_exactly_pinned_noticed_and_scipy_stays_out() -> None:
    """The three pin conditions that a file can show; the fourth, coexistence, needs the image.

    **Exactly pinned**, because the colour summary and the camera-motion estimate are numbers a caller
    compares across calls, and an OpenCV release that changes a colour conversion or the optical-flow
    solver changes them without any contract change. **Headless**, because the server draws nothing,
    and the GUI wheel would pull X11 and Qt libraries into the image. **Noticed**, because the wheel is
    redistributed inside the image with OpenCV's and its bundled libraries' terms. And **no SciPy**: the
    tracker carries its own assignment solver (`pipelines/tracker.py`), so a 40 MB dependency for one
    function would be dead weight; this keeps it from arriving as a convenience later.

    Coexistence with the image's own OpenCV, which DL Streamer loads from `/opt/opencv`, is the
    integration node `tests/integration/test_track_objects.py::test_cv2_and_gvadetect_share_one_process`.
    """
    pyproject = tomllib.loads((REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = pyproject["project"]["dependencies"]
    assert OPENCV_REQUIREMENT in dependencies
    names = {re.split(r"[<>=!~\[ ;]", dependency, maxsplit=1)[0].lower() for dependency in dependencies}
    assert not names & {"opencv-python", "opencv-contrib-python", "scipy"}, sorted(names)

    name, _, version = OPENCV_REQUIREMENT.partition("==")
    manifest = (REPOSITORY_ROOT / "requirements-deploy.txt").read_text(encoding="utf-8")
    assert re.search(rf"^{re.escape(name)}=={re.escape(version)} \\$", manifest, re.MULTILINE), (
        "requirements-deploy.txt does not carry the pinned OpenCV wheel; run make export-python-manifests"
    )
    lock = tomllib.loads((REPOSITORY_ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {(package["name"], package["version"]) for package in lock["package"]}
    assert (name, version) in locked
    assert not any(package_name == "scipy" for package_name, _ in locked)

    notices = (REPOSITORY_ROOT / "THIRD-PARTY-PROGRAMS").read_text(encoding="utf-8")
    assert "Python packages" in notices
    assert f"{name} {version}" in notices


def test_deploy_environment_is_isolated_and_origin_audit_is_executable() -> None:
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    makefile = (REPOSITORY_ROOT / "Makefile").read_text(encoding="utf-8")

    assert "--system-site-packages" not in dockerfile
    assert "ln -s /usr/local/lib/python3.12/dist-packages/gi" in dockerfile
    assert "PYTHONPATH=/usr/lib/python3/dist-packages" not in dockerfile
    assert "PYTHONPATH=/usr/local/lib/python3.12/dist-packages" not in dockerfile
    assert "test-python-image:" in makefile
    assert "audit_python_environment.py" in makefile

    completed = subprocess.run(
        [
            sys.executable,
            str(REPOSITORY_ROOT / "scripts" / "audit_python_environment.py"),
            "--requirements",
            str(REPOSITORY_ROOT / "requirements-deploy.txt"),
            "--skip-gi-check",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_wheel_preparation_is_pinned_to_linux_amd64_cpython_312() -> None:
    makefile = (REPOSITORY_ROOT / "Makefile").read_text(encoding="utf-8")

    assert "--platform manylinux_2_34_x86_64" in makefile
    assert "--platform manylinux2014_x86_64" in makefile
    assert "--python-version 3.12" in makefile
    assert "--implementation cp" in makefile
    assert "--abi cp312" in makefile


def _makefile_variable(makefile: str, name: str) -> str:
    """The single recursive default a Makefile variable is declared with, `$(CURDIR)/` stripped."""
    declared = [line for line in makefile.splitlines() if line.startswith(f"{name} ?=")]
    assert len(declared) == 1, declared
    return declared[0].split("=", 1)[1].strip().replace("$(CURDIR)/", "")


def _ignore_patterns(name: str) -> list[str]:
    lines = (REPOSITORY_ROOT / name).read_text(encoding="utf-8").splitlines()
    return [line.strip().rstrip("/") for line in lines if line.strip() and not line.startswith("#")]


#: A wheel the test seeds into the wheelhouse before running a preparation, standing for "the working
#: wheelhouse this host already had". Whether it survives is the whole question: a failed preparation
#: must leave it, and a successful one must replace it rather than merge into it.
SEEDED_WHEEL = "seeded_stale-0.1-py3-none-any.whl"


def _run_preparation(workspace: Path, *overrides: str, python: str) -> subprocess.CompletedProcess[str]:
    """`make prepare-python-wheels` over a copy of the Makefile, with pip replaced by a stub.

    `PYTHON=/bin/true` is a download that reports success and writes nothing; `PYTHON=/bin/false` is one
    that fails. Neither reaches the network, and the publish step's behaviour is what is under test, not
    pip's. `-o check-python-dependencies` drops the `uv` lock check, which is a gate on *changing*
    dependencies and needs a virtual environment this copy does not have.
    """
    return subprocess.run(
        [
            "make",
            "--directory",
            str(workspace),
            "--old-file",
            "check-python-dependencies",
            "prepare-python-wheels",
            f"PYTHON={python}",
            *overrides,
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def _wheelhouse_workspace(workspace: Path, wheelhouse: Path) -> None:
    """The Makefile, manifests it can read, and a wheelhouse already holding a wheel."""
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "Makefile").write_text((REPOSITORY_ROOT / "Makefile").read_text(encoding="utf-8"), encoding="utf-8")
    (workspace / "requirements-deploy.txt").write_text("nothing==1.0\n", encoding="utf-8")
    (workspace / "requirements-build.txt").write_text("nothing-else==1.0\n", encoding="utf-8")
    wheelhouse.mkdir(parents=True)
    (wheelhouse / SEEDED_WHEEL).write_text("seeded\n", encoding="utf-8")


def test_preparation_publishes_only_a_download_that_finished(tmp_path: Path) -> None:
    """Running the target: a failed download leaves the old wheelhouse, a finished one replaces it.

    This is the defect that shipped. Both targets used to `rm -rf` the wheelhouse and download into it, so
    a pip that failed — an unreachable proxy is enough — left an empty `.wheels`. A launcher that
    tested only that the directory existed took it for prepared on every later run, and the image
    build then failed at `pip install
    --no-index` with `No matching distribution found for annotated-types==0.8.0`: the first requirement
    in the manifest, naming neither the wheelhouse nor the download that never happened.

    Asserted by execution rather than by grepping the Makefile, because the two orderings differ only in
    *where* one path appears. A string test passes for a recipe that renames before it downloads, for one
    whose `rm -rf` was dropped so `mv` nests the new wheels inside the stale ones, and for any future
    `.ONESHELL:` that stops make from ending a recipe at its first failing line.

    The trailing-slash override is here because it was a real regression: staging derived by
    concatenation put `$(WHEELHOUSE).staging` *inside* a `WHEELHOUSE` that ended in `/`, so publishing
    deleted the download it had just made along with the wheelhouse it was replacing.
    """
    for label, overrides in (
        ("default", ()),
        # How tab-completion spells an existing directory, and a shape an operator will type.
        ("trailing slash", (f"WHEELHOUSE={tmp_path / 'trailing' / '.wheels'}/",)),
    ):
        workspace = tmp_path / label.replace(" ", "-")
        wheelhouse = Path(overrides[0].split("=", 1)[1]) if overrides else workspace / ".wheels"
        _wheelhouse_workspace(workspace, wheelhouse)

        failed = _run_preparation(workspace, *overrides, python="/bin/false")
        assert failed.returncode != 0, f"{label}: a failing pip reported success"
        assert (wheelhouse / SEEDED_WHEEL).is_file(), (
            f"{label}: a failed download destroyed the wheelhouse the host already had\n{failed.stdout}{failed.stderr}"
        )
        assert not (wheelhouse / ".manifest-digest").exists(), (
            f"{label}: a failed download published a completion stamp"
        )

        published = _run_preparation(workspace, *overrides, python="/bin/true")
        assert published.returncode == 0, f"{label}: publishing failed\n{published.stdout}{published.stderr}"
        assert (wheelhouse / ".manifest-digest").is_file(), f"{label}: a finished download left no completion stamp"
        assert not (wheelhouse / SEEDED_WHEEL).exists(), (
            f"{label}: the wheelhouse accumulated instead of being replaced"
        )
        # Nothing half-swapped survives either outcome, or the next run would publish it.
        assert sorted(p.name for p in wheelhouse.parent.glob(".wheels*")) == [".wheels"], (
            f"{label}: {sorted(p.name for p in wheelhouse.parent.glob('.wheels*'))}"
        )


def test_the_completion_stamp_records_the_manifests_and_not_their_paths(
    tmp_path: Path,
) -> None:
    """The stamp is a digest of manifest *content*, so it is comparable on another host.

    A launcher prepares again when the stamp disagrees with the manifests in the tree (nothing in
    this repository reads the stamp yet), which is what
    stops a wheelhouse from an older generation of `requirements-deploy.txt` passing for a current one —
    that wheelhouse satisfies every presence check and fails the image build with the same
    unhelpful `No matching distribution found`. A digest over the file *paths* would differ between the
    two preparation targets and every `WHEELHOUSE` override, so it could never be compared.
    """
    workspace = tmp_path / "stamped"
    wheelhouse = workspace / ".wheels"
    _wheelhouse_workspace(workspace, wheelhouse)

    assert _run_preparation(workspace, python="/bin/true").returncode == 0
    stamp = (wheelhouse / ".manifest-digest").read_text(encoding="utf-8")

    expected = subprocess.run(
        ["sha256sum"],
        input=(workspace / "requirements-deploy.txt").read_text(encoding="utf-8")
        + (workspace / "requirements-build.txt").read_text(encoding="utf-8"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert stamp == expected, (stamp, expected)

    # A manifest change has to move it, or the consumer's currency check is decoration.
    (workspace / "requirements-deploy.txt").write_text("nothing==1.1\n", encoding="utf-8")
    assert _run_preparation(workspace, python="/bin/true").returncode == 0
    assert (wheelhouse / ".manifest-digest").read_text(encoding="utf-8") != stamp


#: What the fake `uv` below exports for each group, standing for what `uv.lock` resolves to.
LOCKED_DEPLOY_EXPORT = "locked-deploy==1.0\n"
LOCKED_BUILD_EXPORT = "locked-build==1.0\n"


def _fake_uv(tmp_path: Path, *, failing_group: str = "") -> Path:
    """A `uv` that passes `lock --check` and exports a fixed manifest per group, with no network.

    `failing_group` names an export (`dev` or `build`) that writes the locked content and then exits 1:
    a step that reports failure must fail the gate even when what it left behind happens to match.
    """
    uv = tmp_path / "fake-uv"
    uv.write_text(
        f"""#!/bin/sh
[ "$1" = lock ] && exit 0
output= group=
while [ "$#" -gt 0 ]; do
  case "$1" in
    --output-file) output=$2; shift ;;
    --group) group=dev ;;
    --only-group) group=build ;;
  esac
  shift
done
if [ "$group" = dev ]; then printf '%s' '{LOCKED_DEPLOY_EXPORT}' > "$output"
else printf '%s' '{LOCKED_BUILD_EXPORT}' > "$output"; fi
[ "$group" != '{failing_group}' ]
""",
        encoding="utf-8",
    )
    uv.chmod(0o755)
    return uv


def _run_manifest_check(
    tmp_path: Path, deploy: str, build: str, *, failing_group: str = ""
) -> subprocess.CompletedProcess[str]:
    workspace = tmp_path / "manifests"
    workspace.mkdir(exist_ok=True)
    (workspace / "Makefile").write_text((REPOSITORY_ROOT / "Makefile").read_text(encoding="utf-8"), encoding="utf-8")
    (workspace / "requirements-deploy.txt").write_text(deploy, encoding="utf-8")
    (workspace / "requirements-build.txt").write_text(build, encoding="utf-8")
    return subprocess.run(
        [
            "make",
            "--directory",
            str(workspace),
            "check-python-dependencies",
            f"UV={_fake_uv(tmp_path, failing_group=failing_group)}",
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def test_the_manifest_gate_fails_when_any_one_of_its_steps_fails(tmp_path: Path) -> None:
    """Each export and each comparison is a gate of its own, wherever it sits in the recipe.

    The recipe is one shell line, so its status used to be the last command's: a drifted deploy
    manifest, or an export that failed, passed as long as the build manifest still matched.
    """
    agreeing = _run_manifest_check(tmp_path, LOCKED_DEPLOY_EXPORT, LOCKED_BUILD_EXPORT)
    assert agreeing.returncode == 0, f"{agreeing.stdout}{agreeing.stderr}"

    for label, deploy, build, failing_group in (
        ("drifted deploy manifest", "drifted==2.0\n", LOCKED_BUILD_EXPORT, ""),
        ("drifted build manifest", LOCKED_DEPLOY_EXPORT, "drifted==2.0\n", ""),
        ("failed deploy export", LOCKED_DEPLOY_EXPORT, LOCKED_BUILD_EXPORT, "dev"),
        ("failed build export", LOCKED_DEPLOY_EXPORT, LOCKED_BUILD_EXPORT, "build"),
    ):
        completed = _run_manifest_check(tmp_path, deploy, build, failing_group=failing_group)
        assert completed.returncode != 0, f"{label} passed the gate\n{completed.stdout}"


def test_the_package_check_fails_when_its_manifest_install_fails(tmp_path: Path) -> None:
    """`test-python-package` installs the manifest, then the wheel, then imports; each must gate.

    A fake interpreter stands in for Python: its venv's `pip install --requirement` fails and every other
    call succeeds, so only a recipe that stops at the first failing step reports the failure.
    """
    python = tmp_path / "fake-python"
    python.write_text(
        """#!/bin/sh
if [ "$1" = -m ] && [ "$2" = venv ]; then
  mkdir -p "$3/bin"
  printf '%s\\n' '#!/bin/sh' 'for a in "$@"; do [ "$a" = --requirement ] && exit 1; done' 'exit 0' \\
    > "$3/bin/python"
  chmod +x "$3/bin/python"
fi
""",
        encoding="utf-8",
    )
    python.chmod(0o755)
    workspace = tmp_path / "package"
    workspace.mkdir()
    (workspace / "Makefile").write_text((REPOSITORY_ROOT / "Makefile").read_text(encoding="utf-8"), encoding="utf-8")
    completed = subprocess.run(
        [
            "make",
            "--directory",
            str(workspace),
            "--old-file",
            "package",
            "test-python-package",
            f"PYTHON={python}",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0, f"a failed manifest install passed\n{completed.stdout}"


def test_every_program_that_writes_the_wheelhouse_shares_one_policy() -> None:
    """`deploy.sh` downloads the same wheels for the same image, so it obeys the same two rules.

    Three programs write `.wheels`: both Makefile targets and `deploy.sh`'s `build_image`. Every consumer
    treats a wheelhouse that exists as a download that finished, so one writer that deletes first and
    downloads into place is enough to put a host back in the original failure — and `deploy.sh` did
    exactly that, with its own hand-rolled copy of the resolution flags.

    Read out of the Makefile rather than restated, following `test_runtime_image_pin.py`: a flag added
    there has to reach the deployment script or this fails.
    """
    makefile = (REPOSITORY_ROOT / "Makefile").read_text(encoding="utf-8")
    deploy_script = (REPOSITORY_ROOT / "deploy.sh").read_text(encoding="utf-8")

    resolution = re.search(r"^WHEEL_RESOLUTION := (.*?)(?=\n[^\t])", makefile, re.MULTILINE | re.DOTALL)
    assert resolution, "WHEEL_RESOLUTION is no longer a multi-line := assignment"
    for flag in re.findall(r"--[\w-]+(?:[= ][\w.:_]+)?", resolution.group(1)):
        assert flag in deploy_script, f"deploy.sh does not carry {flag}"

    # Staged, stamped, and never downloaded into the live wheelhouse.
    assert '--dest "${SRC_DIR}/.wheels.staging"' in deploy_script
    assert '--dest "${SRC_DIR}/.wheels"' not in deploy_script
    assert 'rm -rf "${SRC_DIR}/.wheels"' not in deploy_script
    assert 'mkdir -p "${SRC_DIR}/.wheels"' not in deploy_script
    assert ".manifest-digest" in deploy_script
    assert 'mv -T "${SRC_DIR}/.wheels.staging" "${SRC_DIR}/.wheels"' in deploy_script


#: A `WHEELHOUSE` override an operator can reasonably pass, to prove the ignore patterns are globbed on
#: the stem rather than pinned to the default name. `.model-build*` in the same two files exists for the
#: same reason, and its comment records the same trap: these patterns are *matched*, not prefixes.
OVERRIDDEN_WHEELHOUSE_NAME = ".wheels-review"


def test_both_ignore_files_cover_the_scratch_a_preparation_can_leave() -> None:
    """Git and the daemon skip the staging and previous copies, and the daemon still sees `.wheels`.

    Each scratch directory holds a second copy of ~40 MB of wheels and can survive an interrupted run, so
    Git would offer to commit it and every build would upload it. `.wheels` itself is the opposite case:
    `COPY .wheels/ /wheels/` is how the image gets its dependencies, so a pattern broad enough to cover
    both — `.wheels*` — would turn this fix into the very failure it prevents. Hence a glob on the stem
    with the suffix anchored, checked in both directions and against an overridden name too.

    Every name is derived from the Makefile's own variables, so a rename cannot leave this passing.
    """
    makefile = (REPOSITORY_ROOT / "Makefile").read_text(encoding="utf-8")
    wheelhouse = _makefile_variable(makefile, "WHEELHOUSE")
    scratch_names: list[str] = []
    for variable in ("WHEELHOUSE_STAGING", "WHEELHOUSE_PREVIOUS"):
        for wheelhouse_name in (wheelhouse, OVERRIDDEN_WHEELHOUSE_NAME):
            derived = _makefile_variable(makefile, variable).replace("$(WHEELHOUSE)", wheelhouse_name)
            # `$(abspath …)` is what strips a trailing slash so staging stays a sibling; for the name
            # an ignore file matches, unwrap it.
            derived = re.sub(r"\$\(abspath ([^)]*)\)", r"\1", derived)
            assert "$(" not in derived, derived
            scratch_names.append(derived)

    for name in (".gitignore", ".dockerignore"):
        patterns = _ignore_patterns(name)
        for scratch in scratch_names:
            assert any(fnmatch.fnmatchcase(scratch, pattern) for pattern in patterns), (
                f"{name} does not ignore {scratch}"
            )

    build_context_patterns = _ignore_patterns(".dockerignore")
    for visible in (wheelhouse, OVERRIDDEN_WHEELHOUSE_NAME):
        assert not any(fnmatch.fnmatchcase(visible, pattern) for pattern in build_context_patterns), (
            f".dockerignore hides {visible}, which the image build installs from"
        )


def test_the_uv_bootstrap_is_pinned_and_hash_verified() -> None:
    """The one uv pin: exact and hashed, and at or above the floor pyproject.toml requires.

    Developers install uv from this file with `--require-hashes`, and .github/linters/lib/tools.sh installs
    the same wheel for the repository's checks. `[tool.uv] required-version` is only a floor, so this is
    where a Dependabot bump lands, and the floor is what it must not fall below.
    """
    bootstrap = (REPOSITORY_ROOT / ".github" / "bootstrap" / "requirements-uv.txt").read_text(encoding="utf-8")
    pin = re.search(r"^uv==(?P<version>\d+(?:\.\d+)*) \\$", bootstrap, re.MULTILINE)
    assert pin, "requirements-uv.txt must pin uv exactly: uv==<version> followed by its hashes"
    assert re.search(r"--hash=sha256:[0-9a-f]{64}", bootstrap)

    pyproject = tomllib.loads((REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    required = pyproject["tool"]["uv"]["required-version"]
    floor = re.fullmatch(r">=(?P<version>\d+(?:\.\d+)*)", required)
    assert floor, f"[tool.uv] required-version must be a floor (>=X.Y.Z), not {required!r}"

    def version(text: str) -> tuple[int, ...]:
        return tuple(int(part) for part in text.split("."))

    assert version(pin["version"]) >= version(floor["version"]), (
        f"requirements-uv.txt pins uv {pin['version']}, below the {required} pyproject.toml requires"
    )


def test_pep517_build_uses_locked_hash_checked_offline_graph() -> None:
    build_manifest = (REPOSITORY_ROOT / "requirements-build.txt").read_text(encoding="utf-8")
    makefile = (REPOSITORY_ROOT / "Makefile").read_text(encoding="utf-8")

    assert re.search(r"^hatchling==[^\s]+ \\", build_manifest, re.MULTILINE)
    assert "--hash=sha256:" in build_manifest
    assert "--no-build-isolation" in makefile
    assert "PIP_NO_INDEX=1" in makefile
    assert "test-python-package:" in makefile


def test_assumed_external_shapes_stay_in_their_own_binding_module() -> None:
    """The "adopting a real contract is cheap" argument rests entirely on this containment.

    Adopting a real contract is meant to cost rework bounded to one module per contract. That bound
    is a claim about the import graph, so it needs to be falsifiable: an `Interim*` name or an
    `interim-<n>` literal reachable from a service, pipeline, handler, or tool means the bound no
    longer holds.
    """
    production_root = REPOSITORY_ROOT / "src" / "media_mcp"
    interim_name = re.compile(r"\bInterim[A-Z]\w*|\binterim-\d+\b")
    offenders: list[str] = []
    for path in sorted(production_root.rglob("*.py")):
        relative = path.relative_to(production_root)
        # Each contract's own package obviously names its own shapes. The registry that aggregates
        # every assumed model needs no exemption any more: it lives outside this root entirely.
        if relative.parts[:1] == ("integrations",):
            continue
        if interim_name.search(path.read_text(encoding="utf-8")):
            offenders.append(str(relative))
    assert not offenders, "assumed external shapes leaked outside their binding modules: " + ", ".join(offenders)

    # Within `integrations/`, each assumed shape belongs to exactly one service package.
    integrations = production_root / "integrations"
    cross_package: list[str] = []
    for path in sorted(integrations.rglob("*.py")):
        owner = path.relative_to(integrations).parts[0]
        # Every import syntax, not only the prevailing one: `from ...ws3_2_vlm import contract as x`
        # and `import media_mcp.integrations.ws3_2_vlm.contract` reach the same shapes.
        source = path.read_text(encoding="utf-8")
        referenced = set(re.findall(r"from media_mcp\.integrations\.(\w+)(?:\.\w+)* import", source)) | set(
            re.findall(r"import media_mcp\.integrations\.(\w+)", source)
        )
        for module in sorted(referenced - {owner, "_external_mcp"}):
            cross_package.append(f"{path.relative_to(REPOSITORY_ROOT)} imports {module}")
    assert not cross_package, "; ".join(cross_package)
