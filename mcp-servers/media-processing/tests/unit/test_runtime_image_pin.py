"""The pinned base image is one string, and every site that names it agrees.

The digest reaches the runtime through hand-edited copies in three unrelated kinds of file: the
`FROM` line the image is built from, the `RUNTIME_IMAGE` constant each pipeline reports as lineage,
and the `compatibility.image` a model profile is verified against. A re-pin that misses one ships a
tool whose result claims an image it did not run in, and nothing else in the suite compares them.

Provenance records are deliberately outside this check. `tests/media/*.json` `generator` blocks name
the image that *generated* committed bytes, which does not move when the pin does.
"""

import ast
import json
import re
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).parents[2]
DOCKERFILE = REPOSITORY_ROOT / "deploy" / "Dockerfile"
#: Profile documents are package data, so they live beside the code that reads them rather than in a
#: repository-root directory. A glob at the old `models/` location would find nothing and every
#: profile assertion below would pass on an empty set — which is exactly what happened once.
MODEL_PROFILE_ROOT = REPOSITORY_ROOT / "src" / "media_mcp" / "profiles"
#: Where a `RUNTIME_IMAGE` constant may legitimately live. Scanned rather than listed, so a pipeline
#: added later is covered without editing this test.
PYTHON_ROOTS = (REPOSITORY_ROOT / "src", REPOSITORY_ROOT / "tests")
#: The pin must be a digest, never a tag: that is a container-contract requirement, and a tag
#: would let two runs of one gate use different bytes.
DIGEST_REFERENCE = re.compile(r"^[\w./-]+@sha256:[0-9a-f]{64}$")
#: Every pipeline that reports the image it ran in. A pin that stops reaching one of these is the
#: failure this test exists to catch, so their absence from the scan is itself a failure.
PIPELINES_THAT_REPORT_THE_IMAGE = frozenset(
    {
        "src/media_mcp/pipelines/chunk_video.py",
        "src/media_mcp/pipelines/clip_video.py",
        "src/media_mcp/pipelines/detect_objects.py",
        "src/media_mcp/pipelines/extract_audio.py",
        "src/media_mcp/pipelines/sample_frames.py",
    }
)
#: The same floor as above, for the same reason. A glob that stops matching reports "every profile
#: agrees" rather than "no profile was read", so the set of profiles that must be *found* is named
#: here. Add a row when a profile is admitted; that is cheaper than a gate that quietly checks nothing.
PROFILES_THAT_PIN_THE_IMAGE = frozenset(
    {
        "src/media_mcp/profiles/coco-detection-v1.json",
        "src/media_mcp/profiles/person-pose-v1.json",
        "src/media_mcp/profiles/person-reid-v1.json",
        "src/media_mcp/profiles/text-detection-v1.json",
        "src/media_mcp/profiles/text-recognition-digits-v1.json",
        "src/media_mcp/profiles/text-recognition-v1.json",
    }
)


def _dockerfile_base_image() -> str:
    for line in DOCKERFILE.read_text(encoding="utf-8").splitlines():
        if line.startswith("FROM "):
            return line.removeprefix("FROM ").split()[0]
    raise AssertionError(f"no FROM line in {DOCKERFILE}")


def _module_level_runtime_image(path: Path) -> str | None:
    """The value of a module-level `RUNTIME_IMAGE = "..."`, read without importing the module.

    Adjacent string literals are folded by the parser, so the wrapped form every pipeline uses
    arrives here as one constant.
    """
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for statement in module.body:
        if not isinstance(statement, ast.Assign):
            continue
        names = {
            target.id for target in statement.targets if isinstance(target, ast.Name)
        }
        if "RUNTIME_IMAGE" not in names:
            continue
        if isinstance(statement.value, ast.Constant) and isinstance(
            statement.value.value, str
        ):
            return statement.value.value
        raise AssertionError(f"{path}: RUNTIME_IMAGE is not a string literal")
    return None


def _runtime_image_sites() -> dict[str, str]:
    sites: dict[str, str] = {}
    for root in PYTHON_ROOTS:
        for path in sorted(root.rglob("*.py")):
            pinned = _module_level_runtime_image(path)
            if pinned is not None:
                sites[str(path.relative_to(REPOSITORY_ROOT))] = pinned
    return sites


def _compatibility_image_sites() -> dict[str, str]:
    sites: dict[str, str] = {}
    for path in sorted(MODEL_PROFILE_ROOT.glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        pinned = document.get("compatibility", {}).get("image")
        if pinned is not None:
            sites[str(path.relative_to(REPOSITORY_ROOT))] = pinned
    return sites


def test_the_pinned_base_image_is_a_digest_reference() -> None:
    base_image = _dockerfile_base_image()

    assert DIGEST_REFERENCE.match(base_image), (
        f"the Dockerfile must pin a digest, not {base_image!r}"
    )


def test_every_pipeline_that_reports_an_image_was_found_by_the_scan() -> None:
    found = set(_runtime_image_sites())

    assert PIPELINES_THAT_REPORT_THE_IMAGE <= found, (
        "a pipeline stopped declaring RUNTIME_IMAGE: "
        f"{sorted(PIPELINES_THAT_REPORT_THE_IMAGE - found)}"
    )


def test_every_admitted_profile_was_found_by_the_scan() -> None:
    found = set(_compatibility_image_sites())

    assert PROFILES_THAT_PIN_THE_IMAGE <= found, (
        "a profile document stopped declaring compatibility.image, or moved out of the scanned "
        f"directory: {sorted(PROFILES_THAT_PIN_THE_IMAGE - found)}"
    )


def test_the_floor_names_every_profile_document_on_disk() -> None:
    """A floor that lags the catalog is incomplete rather than vacuous, which is quieter and worse.

    The subset assertion above catches the directory moving; it cannot catch a profile admitted without
    a row here, and one already was. Pinning the floor to the directory makes that a loud failure in the
    change that admits the profile, which is the only moment anyone is looking.
    """
    on_disk = {
        str(path.relative_to(REPOSITORY_ROOT))
        for path in MODEL_PROFILE_ROOT.glob("*.json")
    }

    assert set(PROFILES_THAT_PIN_THE_IMAGE) == on_disk, (
        "add the admitted profile to PROFILES_THAT_PIN_THE_IMAGE, or remove the retired one: "
        f"{sorted(on_disk ^ set(PROFILES_THAT_PIN_THE_IMAGE))}"
    )


def test_every_model_profile_pins_the_image_it_was_verified_against() -> None:
    sites = _compatibility_image_sites()
    profiles = {
        str(path.relative_to(REPOSITORY_ROOT))
        for path in MODEL_PROFILE_ROOT.glob("*.json")
    }

    assert set(sites) == profiles, (
        f"model profile without a compatibility.image: {sorted(profiles - set(sites))}"
    )


def test_the_dockerfile_every_runtime_image_and_every_profile_name_one_image() -> None:
    base_image = _dockerfile_base_image()
    sites = {"deploy/Dockerfile": base_image}
    sites.update(_runtime_image_sites())
    sites.update(_compatibility_image_sites())

    disagreeing = {
        location: pinned for location, pinned in sites.items() if pinned != base_image
    }

    assert disagreeing == {}, (
        f"these sites do not name the Dockerfile's {base_image}: {disagreeing}"
    )
