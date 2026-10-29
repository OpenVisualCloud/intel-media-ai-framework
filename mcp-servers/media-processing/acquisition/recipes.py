"""How to acquire one profile: the recipe contract, the selection language, and `required_by`.

A recipe is read only by this package and never at run time. `Dockerfile`'s `COPY models/` does put
these documents in the image, since `models/` now holds nothing else, but nothing there reads them:
the runtime learns what a profile *is* from the committed documents that ship as package data.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from media_mcp.contracts.common import ContractModel

ROOT = Path(__file__).resolve().parents[1]
RECIPES_DIRECTORY = ROOT / "models" / "recipes"
DEFAULT_SELECTION = "default"


class UpstreamTerms(ContractModel):
    """Whose bytes these are and on whose terms, for a profile document that does not exist yet."""

    provider: str
    revision: str
    license: str
    license_url: str
    model_card_url: str


class ProfileDraft(ContractModel):
    """What a proposed document needs that no measurement of the exported bytes can supply.

    Absent for a profile whose document is already committed: repeating `source`, `role` and `pin`
    in the recipe would put the same decision in two files, and the committed document owns it.
    `role` and `pin` are plain strings here because `ModelProfile` owns both enumerations and every
    proposal is validated through it before it is written.

    An export through one of the image's own scripts is pinned by `toolchain`: the image digest plus
    the exporter version that script installs, which is version-pinned and not hash-pinned. Such a
    recipe may still record an upstream release in `upstream.revision`, and that is **provenance,
    not a content pin** — the hashed bytes are an IR produced locally, so the first acquisition is
    trust-on-first-use and every one after it verifies against a human-committed document.
    """

    role: str
    model_family: str
    precision: str
    pin: str
    layout: str
    color_order: str
    upstream: UpstreamTerms
    #: Three inference decisions a first proposal cannot measure either. Each is optional, and absent
    #: means what a proposal has always drafted: the `auto` backend, the plugin's own precision, no
    #: model-proc. Declared here, they reach the proposal so a human reviews them there rather than
    #: adding them by hand on promotion. Plain strings for the reason `role` is one: `ModelProfile`
    #: validates every proposal. `model_proc` is package-relative, a file vendored beside the
    #: committed documents, and the proposal records its hash.
    preprocessing_backend: str | None = None
    precision_hint: str | None = None
    model_proc: str | None = None


#: Which companion a recipe may derive. `yolo26_detect_metadata` takes the image size the export
#: recorded; `yolo26_pose_metadata` takes the one the recipe declares, because a pose profile is run at a
#: size the export never recorded.
DerivationKind = Literal["yolo26_detect_metadata", "yolo26_pose_metadata"]
#: The derivations whose image size is a decision of the recipe rather than a measurement of the export.
DECLARED_SIZE_DERIVATIONS = frozenset({"yolo26_pose_metadata"})


class DeclaredImageSize(ContractModel):
    """The size DL Streamer reshapes a dynamic YOLO network to, as the sidecar's `imgsz` records it.

    A multiple of 32 on both axes, because that is the stride the exported YOLO head is built for:
    any other size changes the anchor grid rather than only the scale.
    """

    height: int = Field(gt=0, multiple_of=32)
    width: int = Field(gt=0, multiple_of=32)


#: A derivation input is named, never pathed: it lands as that one file in a scratch directory the
#: derivation reads read-only, and a separator would let a recipe place it anywhere else.
INPUT_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
#: How a derivation's arguments name its two directories without hard-coding a container path.
INPUTS_TOKEN = "{inputs}"
OUTPUT_TOKEN = "{output}"


class DerivationInput(ContractModel):
    """One upstream file a derivation reads, pinned the way a `direct` profile pins its files.

    Fetched through the `direct` engine's own path: an allowlisted origin checked again after every
    redirect, then size and hash verified before anything reads it.
    """

    name: str = Field(pattern=INPUT_NAME_PATTERN)
    url: str
    size_bytes: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


#: The committed programs a `fetch_then_derive` recipe may run, by file name under
#: `acquisition/in_image/`. Closed, because the program is part of what the derived bytes are a
#: function of: a recipe naming a script outside this repository would make them a function of
#: something nobody reviewed.
NetworkDerivationScript = Literal["make_digit_model.py"]


class NetworkDerivation(ContractModel):
    """The program that builds the network from the verified inputs, inside the pinned image, offline.

    `arguments` follow the script's own name. `{inputs}/<name>` is a declared input and `{output}`
    is the directory the network is written into; anything else passes through unchanged.
    """

    script: NetworkDerivationScript
    arguments: list[str]


class AcquisitionRecipe(ContractModel):
    """How to acquire one profile."""

    profile_id: str
    profile_version: int = Field(ge=1)
    #: `direct` fetches committed URLs from an allowlisted origin. `dlstreamer_samples` runs one of
    #: the pinned image's own download scripts, which is the difference the `pin` field records.
    #: `fetch_then_derive` fetches `inputs` the way `direct` fetches a file, then runs `derivation`
    #: on them in the pinned image with no network: the inputs are hash-pinned, and the network the
    #: profile records is built here from them.
    engine: Literal["direct", "dlstreamer_samples", "fetch_then_derive"]
    #: The argument vector to run inside the image, its first element an image-relative script path.
    #: `{models}` is substituted with the container's build directory. Whether that argv actually
    #: runs is proven by executing it in the pinned image, never by reading the script it names.
    arguments: list[str] = Field(default_factory=list)
    #: Where under the build directory the export leaves its IR. This is a property of the script
    #: named in `arguments`: the samples wrapper writes `public/<name>/{FP32,FP16}`, while a
    #: per-source script flattens its export straight into the directory it is given.
    produces: str | None = None
    #: The companion file this profile's network needs beside it in the cache, derived here rather
    #: than taken from the export. Declared per recipe because it is a property of the network: an
    #: Open Model Zoo IR carries its post-processing in a vendored model-proc and needs none, and
    #: writing a YOLO document beside a model that is not one would be a lie in the cache.
    derives: DerivationKind | None = None
    #: The inference geometry a `yolo26_pose_metadata` sidecar records. Only that derivation takes
    #: one: the detection sidecar measures the size from the export, and a declared size beside it
    #: would be a second source for the same value. The committed document pins the result through
    #: the sidecar's hash.
    image_size: DeclaredImageSize | None = None
    bundles: list[str] = Field(default_factory=list)
    #: Repository-relative test modules that resolve this profile. A profile named here is a
    #: prerequisite rather than an option, so offline verification refuses to pass without it: the
    #: suites listed run inside a container that cannot install a model, and `--verify-only` is the
    #: last host step before them.
    required_by: list[str] = Field(default_factory=list)
    draft: ProfileDraft | None = None
    #: What a `fetch_then_derive` recipe fetches, and the program it runs on them. Nothing else may
    #: declare either.
    inputs: list[DerivationInput] = Field(default_factory=list)
    derivation: NetworkDerivation | None = None

    @model_validator(mode="after")
    def _declare_a_size_exactly_where_the_derivation_reads_one(self) -> "AcquisitionRecipe":
        reads_a_declared_size = self.derives in DECLARED_SIZE_DERIVATIONS
        if reads_a_declared_size and self.image_size is None:
            raise ValueError(
                f"{self.derives} records the size the profile runs at, which the export does not "
                "know; declare it as `image_size`"
            )
        if not reads_a_declared_size and self.image_size is not None:
            raise ValueError(
                "`image_size` is read only by a derivation that records a declared size; "
                f"{self.derives or 'no derivation'} would ignore it"
            )
        return self

    @model_validator(mode="after")
    def _declare_inputs_exactly_where_the_engine_derives(self) -> "AcquisitionRecipe":
        derives_the_network = self.engine == "fetch_then_derive"
        if not derives_the_network and (self.inputs or self.derivation is not None):
            raise ValueError("only a fetch_then_derive recipe declares inputs and a derivation")
        if derives_the_network:
            _require_a_derivation_route(self)
        return self


def _require_a_derivation_route(recipe: AcquisitionRecipe) -> None:
    """Inputs and a derivation over exactly them, and none of an export engine's own settings."""
    if not recipe.inputs or recipe.derivation is None:
        raise ValueError("a fetch_then_derive recipe declares its inputs and its derivation")
    if recipe.arguments or recipe.produces is not None:
        raise ValueError(
            "a fetch_then_derive recipe builds its network with its derivation, so an export "
            "`arguments` or `produces` would describe a route nothing runs"
        )
    names = [spec.name for spec in recipe.inputs]
    if len(set(names)) != len(names):
        raise ValueError(f"derivation inputs are named once each: {names}")
    referenced = {
        argument.removeprefix(f"{INPUTS_TOKEN}/")
        for argument in recipe.derivation.arguments
        if argument.startswith(f"{INPUTS_TOKEN}/")
    }
    if not referenced <= set(names):
        raise ValueError(
            f"the derivation reads inputs the recipe does not declare: {sorted(referenced - set(names))}"
        )


def load_recipes() -> dict[str, AcquisitionRecipe]:
    recipes: dict[str, AcquisitionRecipe] = {}
    for path in sorted(RECIPES_DIRECTORY.glob("*.json")):
        recipe = AcquisitionRecipe.model_validate_json(path.read_text(encoding="utf-8"))
        if recipe.profile_id != path.stem:
            raise RuntimeError(f"recipe {path.name} names profile {recipe.profile_id}")
        recipes[recipe.profile_id] = recipe
    return recipes


def required_profiles() -> dict[str, list[str]]:
    """The profiles a committed recipe declares a test suite depends on, by identifier.

    Declared in the recipe rather than inferred, because the two states are indistinguishable from
    the cache alone: a profile with no bytes is normally just uninstalled — the catalog is larger
    than any one machine needs — while one a containerised suite resolves is a missing prerequisite.
    """
    return {
        recipe.profile_id: list(recipe.required_by)
        for recipe in load_recipes().values()
        if recipe.required_by
    }


def select_recipes(selection: str) -> list[AcquisitionRecipe]:
    """Resolve a comma-separated selection of profile identifiers and bundle names."""
    recipes = load_recipes()
    selected: dict[str, AcquisitionRecipe] = {}
    for name in (token.strip() for token in selection.split(",") if token.strip()):
        if name in recipes:
            selected[name] = recipes[name]
            continue
        bundle = {
            profile_id: recipe
            for profile_id, recipe in recipes.items()
            if name in recipe.bundles
        }
        if not bundle:
            raise RuntimeError(
                f"no profile or bundle named {name}; "
                f"profiles: {sorted(recipes)}; "
                f"bundles: {sorted({b for r in recipes.values() for b in r.bundles})}"
            )
        selected.update(bundle)
    return list(selected.values())
