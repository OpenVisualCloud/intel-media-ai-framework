"""The local model profile contract, its committed documents, and their resolution.

A profile document is a **contract this code enforces**, not deployment configuration, so the
committed documents ship *with* the code as package data under `media_mcp/profiles/` and load
through `importlib.resources`. Four consequences, and they are the reason for the location:

- The runtime always knows where profile documents are — in a wheel install as much as in the
  pinned image — so no environment variable names a committed one and none can name a path that only
  exists inside a container.
- **Relative references resolve against the package**, never against the document's own parent or
  the cache root. A vendored model-proc is package data beside the document; resolving it against
  the ignored cache would look for `<cache>/model-proc/…` and fail every call.
- Hashes travel in Git and in the wheel together.
- The runtime never learns what a profile *is* from the ignored cache. **The committed document is
  authoritative and the cache holds only bytes**, which is what keeps offline verification
  meaningful: no committed profile trusts digests derived from bytes that just arrived.

**Installed** therefore means a committed profile whose bytes are present in the cache **at the
recorded size**. Discovery checks exactly that — path policy plus a `stat`, even for a
multi-gigabyte network — because full hash verification belongs per call, before any inference
element exists. Absent bytes mean the profile is simply not
installed; a path policy violation, a wrong size, or one file of a pair is an operator error this
module names, and the composition boundary turns into a startup failure rather than a silently
missing tool.

**What startup cannot see is content.** A file of the recorded length holding the wrong bytes
passes discovery by design, and the per-call resolver's hash is the only thing that rejects it — as
`MODEL_PROFILE_UNAVAILABLE`, on the call rather than at startup. The two checks are not redundant
and neither replaces the other.

**The operator tier is the one labelled exception to all of the above.** A deployment may name an
operator profile root, and its documents are installed beside the committed ones so a tool's model can be
swapped without a commit or an image rebuild. What the package location gave a committed document, that
tier gets by other means: the identifier carries a 64-bit digest of the document's own content, so any
accidental or casual change to the document changes the identifier; `pin` must be `operator_supplied`, which a committed
document may not claim; the model-proc resolves under that root by its own SHA-256; and the document is
read once at discovery and never again. Its bytes absent is an error rather than a profile that is simply
not installed, because the operator wrote the document to serve it. Nothing upstream corroborates its
hashes and nobody here reviewed it — that is what `operator_supplied` declares.
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from importlib import resources
import json
from math import isfinite
import os
from pathlib import Path, PurePosixPath
import re
from typing import Annotated, Literal

from anyio import to_thread

from pydantic import Field, model_validator

from media_mcp.assets.admission import ExternalAssetVerifier
from media_mcp.contracts.common import ContractModel
from media_mcp.paths import contained_regular_file, sha256_stream

#: The roles a tool selects a profile by. A role is not a tool: `run_frame_ocr` will compose a text
#: detector with a text recogniser, which is a property of that tool rather than of either profile.
#: An image role is one network over frames, and `ModelProfile` describes it.
ImageProfileRole = Literal[
    "object_detection",
    "text_detection",
    "text_recognition",
    "pose_estimation",
    "person_reidentification",
]
#: The image roles whose network runs in `gvadetect`, the one inference element with a `threshold`
#: property (measured with `gst-inspect-1.0` in the pinned image). Re-identification and recognition both
#: run in `gvainference`, which has none, so a document for either records no threshold rather than a
#: value nothing reads.
THRESHOLD_ROLES = frozenset({"object_detection", "text_detection", "pose_estimation"})
#: The image roles whose adapter passes `inference.precision_hint` to its element. Only the recogniser
#: today; a hint on any other role would be recorded and then ignored, compiling in the plugin's
#: default under a document that says otherwise. Widen this together with the adapter that applies it.
PRECISION_HINT_ROLES = frozenset({"text_recognition"})
#: Every role is an image role until a local speech profile exists.
ProfileRole = ImageProfileRole

_DOCUMENT_SUFFIX = ".json"
_PROFILES_PACKAGE = "media_mcp.profiles"

#: Every operator profile identifier starts with this, and no committed one may: the prefix is how a
#: reader of a request or a lineage record tells a profile this repository reviewed from one it did not.
OPERATOR_PREFIX = "operator."
#: The name an operator chooses for a model. The identifier appends the content digest to it.
OPERATOR_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")
#: Sixty-four bits of the content digest. A deliberate trade: an identifier an operator types and reads
#: in a log, still long enough that any accidental or casual change to a document changes it.
_OPERATOR_DIGEST_LENGTH = 16
_OPERATOR_ID = re.compile(rf"operator\.[a-z0-9][a-z0-9-]*-[0-9a-f]{{{_OPERATOR_DIGEST_LENGTH}}}")
#: Where an operator profile's model-proc lives inside the operator root, named by its own SHA-256.
OPERATOR_MODEL_PROC_DIRECTORY = "model-proc"
#: `model_info/model_type` values DL Streamer translates only by reading `SIDECAR_NAME` beside the
#: network. Without it `gvadetect` refuses to preroll and a call reports nothing, never an error.
SIDECAR_MODEL_TYPES = frozenset({"YOLO"})
#: The one name the inference element reads a metadata sidecar under, derived from nothing it is handed.
SIDECAR_NAME = "metadata.yaml"


class ModelProfileError(RuntimeError):
    code = "MODEL_PROFILE_UNAVAILABLE"
    #: Declared so this reads as the coded failure `OperationFailure.inference_stage` expects, which
    #: reads both `.code` and `.retryable` off whatever it is handed. It is never retryable: a missing
    #: document, a wrong profile version, or a checksum that does not match will not fix itself.
    retryable = False


class OperatorProfileError(ModelProfileError):
    """An operator profile document, or its bytes, that cannot be installed.

    Its own class because the subject is the deployment rather than this repository: the composition
    boundary names the operator root's variable for it, where a committed document's failure is a
    packaging defect and names no variable at all.
    """


def profiles_directory() -> Path:
    """The directory holding the committed profile documents and their vendored model-proc files.

    A real filesystem directory is required rather than merely a readable resource: path policy,
    `stat`, and streamed hashing all operate on paths, so a zipped install would have to be
    materialised first and is refused here instead of failing deep inside verification.
    """
    directory = resources.files(_PROFILES_PACKAGE)
    if not isinstance(directory, Path):
        raise ModelProfileError("The model profile package is not readable as a directory.")
    return directory


class ProfileSource(ContractModel):
    """Where the bytes come from and on whose terms, recorded whether or not they are downloadable."""

    provider: str
    revision: str
    license: str
    license_url: str
    model_card_url: str


#: What one recorded file is *for*. Closed on purpose: a role the runtime does not know would name a
#: file nothing resolves, nothing verifies, and nothing publishes. `metadata` is a companion file the
#: inference element reads by itself from the network's own directory — measured in the pinned image,
#: an Ultralytics export declares `model_type=YOLO`, which is not a converter name, and DL Streamer
#: translates it only by reading `metadata.yaml` beside the `.xml`. Absent, `gvadetect` refuses to
#: preroll with "post-processing is NULL" and the pipeline reaches end of stream having detected
#: nothing, which is this repository's known silent failure.
ModelFileRole = Literal["network", "weights", "metadata"]


class ModelFileSpec(ContractModel):
    role: ModelFileRole
    #: Cache-relative, so the same document describes the host cache and the read-only mount.
    path: str
    #: Present only where the file is fetched directly from its allowlisted origin. A model exported
    #: by a script inside the pinned image has no single URL, and inventing one would claim a
    #: content pin the profile does not have — see `pin`.
    url: str | None = None
    size_bytes: int
    sha256: str


class ModelProcSpec(ContractModel):
    #: Package-relative: resolved inside `profiles_directory()`, never against the cache.
    path: str
    sha256: str


class StaticInputShape(ContractModel):
    kind: Literal["static"]
    width: int
    height: int
    layout: str
    color_order: str


class DynamicInputShape(ContractModel):
    """A network whose spatial dimensions are dynamic.

    `gvadetect` accepts one **only** when no model-proc declares a resize. Measured in the pinned
    image: with a resize-declaring model-proc the element fails at construction with "Dynamic
    resize: Model width dimension shall be static"; with no model-proc the same network loads and
    returns detections. So the two are mutually exclusive rather than merely discouraged.
    """

    kind: Literal["dynamic"]
    layout: str
    color_order: str


InputShape = Annotated[StaticInputShape | DynamicInputShape, Field(discriminator="kind")]


class ModelFingerprint(ContractModel):
    """The durable pin: it moves when behaviour moves, where a weights hash moves on every export.

    A re-export of the same upstream revision can produce different bytes and the same network. The
    file hashes still gate what the runtime loads; this is what tells a human whether a divergence
    is a rebuild or a different model.
    """

    digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    #: `model_info/model_type` as the network declares it — a measured literal, never a converter
    #: name: an Ultralytics export reads `YOLO`, not `yolo_v11`. Null where the network carries no
    #: `model_info` at all, which is the measured state of both Open Model Zoo profiles here, and
    #: means post-processing comes from the model-proc instead.
    model_type: str | None
    #: The labels in the order the runtime emits them, from `model_info/labels` where the network
    #: declares them and from the model-proc otherwise. Recorded verbatim, including a background
    #: entry and DL Streamer's underscored spelling: normalising would discard the ordering check
    #: this field exists for.
    labels: list[str]


#: The runtime precisions a profile may pin, spelled as OpenVINO's CPU plugin spells them. Closed to
#: the two measured in the pinned image: `f16` is a valid hint on other hardware and was never run
#: here, so a document naming it would record a value nobody has seen the element accept.
InferencePrecision = Literal["f32", "bf16"]


class ModelInferenceSpec(ContractModel):
    device: str
    preprocessing_backend: str
    #: Constrained to the one value the adapter actually produces, because neither is wired to the
    #: inference element and neither is reported in lineage. Both are real `gvadetect` properties, so
    #: a document recording 4 would read as a batching decision that nothing honours — the same defect
    #: `preprocessing_backend` carried until it was wired up. A profile must record its batch settings;
    #: claiming a value the runtime ignores is not recording them, so widening either one
    #: means passing it to the element and asserting it in the published lineage, in the same change.
    batch_size: Literal[1]
    inference_interval: Literal[1]
    #: The detector's confidence floor. Required, and null exactly where the role's inference element
    #: has no such property; `ModelProfile` holds the pairing, since only it knows the role.
    threshold: float | None
    #: The precision OpenVINO computes in, as its `INFERENCE_PRECISION_HINT` value. This is not the IR
    #: precision `ModelProfile.precision` records: an FP32 IR still runs in bf16 on a CPU with bf16
    #: support unless the element is told otherwise (measured in the pinned image), and for
    #: the PP-OCRv5 digits head that default decides the result. The hint cannot live in the IR: the
    #: CPU plugin ignores `rt_info/runtime_options/INFERENCE_PRECISION_HINT`.
    #:
    #: Null keeps the plugin's own default, which is what every profile committed before this field
    #: runs, so an absent value changes no element. Pinning one is a measured decision per profile.
    precision_hint: InferencePrecision | None = None


class ModelCompatibility(ContractModel):
    image: str
    gstreamer: str
    dl_streamer: str


class ModelProfile(ContractModel):
    profile_id: str
    #: The profile's own version, from 1. Part of a profile's identity rather than metadata: a tool
    #: selects a profile by identifier *and* version, so re-cutting a profile's bytes under the same
    #: identifier is a new version rather than a silent substitution.
    profile_version: int = Field(ge=1)
    role: ImageProfileRole
    model_family: str
    precision: str
    source: ProfileSource
    files: list[ModelFileSpec]
    #: Null where the network's own `rt_info` carries post-processing. Passing a model-proc anyway
    #: can *suppress* that metadata, so more configuration is sometimes the defect.
    model_proc: ModelProcSpec | None = None
    input: InputShape
    fingerprint: ModelFingerprint
    inference: ModelInferenceSpec
    compatibility: ModelCompatibility
    #: How strongly the bytes are pinned, because the pinned image's acquisition capability is
    #: uneven and a catalog may not claim a pin it does not have. `content_hash` is a committed URL,
    #: size and hash from an allowlisted origin, re-validated after any redirect — the only class
    #: that survives a hostile origin. `upstream_revision` is a named upstream release or commit,
    #: fetched by one of the image's own scripts, or fetched as hash-pinned inputs from an allowlisted
    #: origin and turned into the recorded network by a committed `fetch_then_derive` program in the
    #: pinned image. Either way the recorded bytes are produced locally and have no origin allowlist
    #: of their own. `toolchain` is pinned only by the image digest and
    #: whatever that script pins, which is the weakest of the three: an exporter version where the
    #: script exports, and nothing at all where it fetches prebuilt bytes from a moving reference.
    #:
    #: **A first acquisition of anything not fetched as ready-made bytes is trust-on-first-use, and
    #: a revision pin does not remove that.** Where the recorded files are an IR *exported* locally,
    #: the hashed bytes are produced by a toolchain that is version-pinned and not hash-pinned, so no
    #: upstream statement corroborates them however precisely the weights were named. Only the
    #: acquisitions after the first verify against a human-committed document.
    #:
    #: `operator_supplied` is the fourth class and the only one a committed document may not claim. It
    #: marks an operator profile: a document `make describe-model` wrote from bytes the operator put in
    #: the cache, with the hashes taken from those bytes. That is trust-on-first-use with nothing
    #: upstream corroborating it, and no human of this repository ever reviews it; what the runtime
    #: still guarantees is that the content-derived identifier names exactly these bytes, checked per
    #: call. Discovery requires it of every operator document and refuses it in the package.
    pin: Literal["content_hash", "upstream_revision", "toolchain", "operator_supplied"]

    @model_validator(mode="after")
    def _refuse_a_dynamic_shape_with_a_model_proc(self) -> "ModelProfile":
        # Refused here, at the configuration boundary, because `gvadetect` refuses it at element
        # construction: an input shape the inference element cannot accept is a profile rejection
        # rather than a pipeline that fails to start.
        if self.input.kind == "dynamic" and self.model_proc is not None:
            raise ValueError(
                "a dynamic input shape and a model-proc are mutually exclusive: the element "
                "requires a static width once a model-proc declares a resize"
            )
        return self

    @model_validator(mode="after")
    def _record_a_threshold_exactly_where_the_element_reads_one(self) -> "ModelProfile":
        reads_one = self.role in THRESHOLD_ROLES
        if reads_one and self.inference.threshold is None:
            raise ValueError(f"a {self.role} profile records the threshold its detector filters by")
        if not reads_one and self.inference.threshold is not None:
            raise ValueError(
                f"a {self.role} profile records no threshold: its inference element has none, so a "
                "recorded value would be a filtering decision nothing honours"
            )
        return self

    @model_validator(mode="after")
    def _record_a_precision_hint_only_where_the_adapter_applies_one(self) -> "ModelProfile":
        if self.inference.precision_hint is not None and self.role not in PRECISION_HINT_ROLES:
            raise ValueError(
                f"a {self.role} profile records no precision_hint yet: its adapter does not pass one "
                "to the element, so the recorded value would compile in the plugin's default"
            )
        return self

    @model_validator(mode="after")
    def _require_a_network_and_its_weights(self) -> "ModelProfile":
        # The sidecar is additional and never a substitute: whether a profile needs one is a property
        # of its network, so this requires the pair and permits at most one companion.
        roles = sorted(file_spec.role for file_spec in self.files)
        if roles not in (["network", "weights"], ["metadata", "network", "weights"]):
            raise ValueError(
                "a profile records exactly one network file and one weights file, "
                "and at most one metadata sidecar"
            )
        return self

    @model_validator(mode="after")
    def _require_the_recorded_files_to_be_siblings(self) -> "ModelProfile":
        # Two relations the runtime cannot express as a path and cannot check later, because nothing
        # is ever handed the paths they govern:
        #
        # - **the sidecar is found beside the network.** DL Streamer derives its path by replacing the
        #   network file's own name, so a document recording it anywhere else validates, verifies,
        #   discovers and hashes — and then `gvadetect` reports "post-processing is NULL", refuses to
        #   preroll, and surfaces as `MEDIA_CORRUPT`: a model-supply defect diagnosed as corrupt media
        #   from a fully verified profile.
        # - **the weights are found by stem beside the network.** OpenVINO reads `<stem>.bin` next to
        #   `<stem>.xml`, so the recorded weights path decides what is *verified* and never what the
        #   loader opens — a document naming a different stem verifies one file and loads another.
        #
        # The loader relies on the sidecar relation; this validator is what makes it true of a
        # document.
        directories = {PurePosixPath(file_spec.path).parent for file_spec in self.files}
        if len(directories) != 1:
            raise ValueError(
                "every recorded file shares one cache directory: the inference element finds the "
                f"metadata sidecar and the weights beside the network, not at {sorted(map(str, directories))}"
            )
        stems = {
            file_spec.role: PurePosixPath(file_spec.path).stem
            for file_spec in self.files
            if file_spec.role in ("network", "weights")
        }
        if len(set(stems.values())) != 1:
            raise ValueError(
                "the weights file shares the network's stem, because OpenVINO finds it by name "
                f"rather than by a recorded path: {stems}"
            )
        return self

    @model_validator(mode="after")
    def _require_an_origin_for_a_content_hash_pin(self) -> "ModelProfile":
        if self.pin == "content_hash" and any(
            file_spec.url is None for file_spec in self.files
        ):
            raise ValueError("a content_hash pin records the origin URL of every file")
        return self


@dataclass(frozen=True)
class ResolvedModelProfile:
    manifest: ModelProfile
    network_path: Path
    #: Null together, for a profile whose post-processing lives in the network's own metadata.
    model_proc_path: Path | None
    network_sha256: str
    weights_sha256: str
    model_proc_sha256: str | None


class ModelProfileResolver:
    def __init__(self, *, manifest_path: Path, cache_root: Path) -> None:
        self._manifest_path = manifest_path
        self._cache_root = cache_root
        #: Set only for an operator profile, whose document lives in a directory the operator can
        #: edit while the server runs. Resolving against the text read at discovery keeps the
        #: identifier meaning the document that was checked, rather than whatever the file says now.
        self._captured_document: str | None = None
        #: Where a recorded model-proc resolves. `None` is the profiles package.
        self._model_proc_root: Path | None = None

    @classmethod
    def captured(
        cls, document_text: str, *, manifest_path: Path, cache_root: Path, model_proc_root: Path
    ) -> "ModelProfileResolver":
        """A resolver over a document already read and checked, which never reads the file again.

        `model_proc_root` is the operator root, never the package, the cache, or wherever the
        document happens to sit: a recorded `model-proc/<sha256>.json` resolves there and nowhere
        else. Bytes are still sized and hashed on every call, exactly as for a committed profile.
        """
        resolver = cls(manifest_path=manifest_path, cache_root=cache_root)
        resolver._captured_document = document_text
        resolver._model_proc_root = model_proc_root
        return resolver

    async def resolve(
        self, profile_id: str, *, profile_version: int | None = None
    ) -> ResolvedModelProfile:
        # Resolution reads and hashes files, so the worker must not be abandoned: cancellation
        # waits for it to finish rather than letting this coroutine return while the thread keeps
        # reading. `_verify_sha256` observes cancellation between chunks so that wait stays short.
        return await to_thread.run_sync(
            self._resolve_sync, profile_id, profile_version, abandon_on_cancel=False
        )

    def _resolve_sync(
        self, profile_id: str, profile_version: int | None
    ) -> ResolvedModelProfile:
        try:
            profile = ModelProfile.model_validate_json(self._document_text())
        except (OSError, ValueError) as error:
            raise ModelProfileError("The model profile is unavailable.") from error
        if profile.profile_id != profile_id:
            raise ModelProfileError("The model profile is unavailable.")
        # The version is optional only because nothing else selects a profile by identifier alone any
        # more; every admitted caller passes one, and a mismatch is as unavailable as a wrong id.
        if profile_version is not None and profile.profile_version != profile_version:
            raise ModelProfileError("The model profile is unavailable.")

        files = {file_spec.role: file_spec for file_spec in profile.files}
        try:
            # Every recorded file, not only the two a caller is handed a path to. A metadata sidecar
            # is found by the inference element itself, so nothing here needs its path — and a file
            # nothing resolves is a file nothing would have hashed, while this one selects which
            # converter runs. Verifying it here keeps the ordering property total.
            verified = {
                role: self._verified_cache_file(file_spec)
                for role, file_spec in files.items()
            }
            network_path = verified["network"]
            model_proc_path = self._verified_model_proc(profile.model_proc)
        except (KeyError, OSError, ValueError) as error:
            raise ModelProfileError("The model profile is unavailable.") from error

        return ResolvedModelProfile(
            manifest=profile,
            network_path=network_path,
            model_proc_path=model_proc_path,
            network_sha256=files["network"].sha256,
            weights_sha256=files["weights"].sha256,
            model_proc_sha256=None if profile.model_proc is None else profile.model_proc.sha256,
        )

    def _document_text(self) -> str:
        if self._captured_document is not None:
            return self._captured_document
        return self._manifest_path.read_text(encoding="utf-8")

    def _verified_cache_file(self, file_spec: ModelFileSpec) -> Path:
        path = self._safe_path(self._cache_root, file_spec.path)
        if path.stat().st_size != file_spec.size_bytes:
            raise ValueError("model size mismatch")
        self._verify_sha256(path, file_spec.sha256)
        return path

    def _verified_model_proc(self, model_proc: ModelProcSpec | None) -> Path | None:
        # Package data, so this resolves against the profiles package rather than against the
        # document's own parent or the cache root: a document read from anywhere — a proposal under
        # review, a tampered copy in a test — still points at the vendored bytes Git tracks. An
        # operator profile is the one exception, and it names its root explicitly.
        if model_proc is None:
            return None
        root = profiles_directory() if self._model_proc_root is None else self._model_proc_root
        path = self._safe_path(root, model_proc.path)
        self._verify_sha256(path, model_proc.sha256)
        return path

    @staticmethod
    def _safe_path(root: Path, relative_path: str) -> Path:
        return contained_regular_file(root, relative_path, kind="model")

    @staticmethod
    def _verify_sha256(path: Path, expected: str) -> None:
        # Hashed from an already-open descriptor rather than by path. Path policy has just resolved
        # and stat-ed this path, and checking a path and then opening it leaves a window in which the
        # two can differ; offline verification closes that window through the same opener, so this
        # file does not hold both patterns.
        #
        # Cancellation applies: this runs on the non-abandonable worker thread `resolve` starts, and
        # a model file is large enough that hashing it to the end would delay teardown.
        with ExternalAssetVerifier.open_regular_file(path) as source:
            digest, _ = sha256_stream(source, check_cancelled=True)
        if digest != expected:
            raise ValueError("model checksum mismatch")


class InstalledProfiles:
    """The committed profiles whose bytes are present in one cache, and any operator profiles, with a
    resolver for each.

    Discovery is the startup half of the model path and it holds one discriminating rule: bytes
    absent means the profile is not installed, which is normal and expected, while bytes present at
    anything other than the recorded size — or a path policy violation, or one file of a pair —
    raises `ModelProfileError` naming the profile. The composition boundary reports that as a startup
    configuration failure: a cache that disagrees with a committed document must not read as a tool
    that quietly does not exist.

    It does **not** read content, so a file of the right length holding the wrong bytes is installed
    as far as this class is concerned. `ModelProfileResolver` hashes on every call, which is where
    that case is caught; do not mistake the cheap check here for the whole verification.
    """

    def __init__(self, entries: Sequence[tuple[ModelProfile, "ModelProfileResolver"]]) -> None:
        self._entries = tuple(entries)

    @classmethod
    def discover(cls, cache_root: Path, operator_root: Path | None = None) -> "InstalledProfiles":
        """The committed profiles with bytes in `cache_root`, then every operator profile.

        An operator profile differs in one rule worth knowing: its bytes absent is an error rather
        than a profile that is not installed, because the operator wrote the document for bytes they
        meant to supply, and the only reason to keep it in the root is to serve it.
        """
        entries: list[tuple[ModelProfile, ModelProfileResolver]] = []
        committed = [
            (document, _committed_profile(document))
            for document in sorted(profiles_directory().glob(f"*{_DOCUMENT_SUFFIX}"))
        ]
        for document, profile in committed:
            if not _cached_bytes_present(profile, cache_root):
                continue
            entries.append(
                (profile, ModelProfileResolver(manifest_path=document, cache_root=cache_root))
            )
        if operator_root is not None:
            pinned = common_compatibility([profile for _, profile in committed])
            entries.extend(_operator_entries(operator_root, cache_root, pinned))
        return cls(entries)

    def for_role(self, role: ProfileRole) -> list[ModelProfile]:
        return [profile for profile, _ in self._entries if profile.role == role]

    def resolvers_for_role(
        self, role: ProfileRole
    ) -> Mapping[tuple[str, int], ModelProfileResolver]:
        return {
            (profile.profile_id, profile.profile_version): resolver
            for profile, resolver in self._entries
            if profile.role == role
        }


def _committed_profile(document: Path) -> ModelProfile:
    try:
        profile = ModelProfile.model_validate_json(document.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        # Package data, so this is a defect in this repository rather than in a deployment.
        raise ModelProfileError(f"The committed profile {document.name} is invalid.") from error
    # The operator tier's two markers are refused here, so neither can be borrowed by package data:
    # a reader must be able to tell a reviewed profile from an unreviewed one by its identifier alone.
    if profile.pin == "operator_supplied" or profile.profile_id.startswith(OPERATOR_PREFIX):
        raise ModelProfileError(
            f"The committed profile {document.name} claims the operator tier, which only a "
            "document in the operator root may."
        )
    return profile


def _cached_bytes_present(profile: ModelProfile, cache_root: Path) -> bool:
    """Whether every file of `profile` is present in `cache_root`, at its recorded size.

    Presence only: path policy and a `stat`. Anything present that disagrees with the document —
    an escaping link, a directory, a special file, a wrong size, or one file of a pair — raises.
    """
    present = [_cached_file_present(profile, file_spec, cache_root) for file_spec in profile.files]
    if any(present) and not all(present):
        raise ModelProfileError(
            f"The cached bytes of {profile.profile_id} are incomplete."
        )
    return all(present)


def _cached_file_present(
    profile: ModelProfile, file_spec: ModelFileSpec, cache_root: Path
) -> bool:
    try:
        path = contained_regular_file(cache_root, file_spec.path, kind="model")
    except FileNotFoundError:
        return False
    except (OSError, ValueError) as error:
        raise ModelProfileError(
            f"The cached bytes of {profile.profile_id} are not usable."
        ) from error
    if path.stat().st_size != file_spec.size_bytes:
        raise ModelProfileError(
            f"The cached bytes of {profile.profile_id} do not match its recorded size."
        )
    return True


def operator_content_digest(document: Mapping[str, object]) -> str:
    """SHA-256 over the canonical JSON of an operator document with its `profile_id` removed.

    Canonical means sorted keys and separator-tight JSON, so the digest is a property of the content
    rather than of its formatting. The document records the size and SHA-256 of every file and of its
    model-proc, so this digest pins the bytes too.
    """
    content = {key: value for key, value in document.items() if key != "profile_id"}
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()


def operator_profile_id(name: str, document: Mapping[str, object]) -> str:
    """`operator.<name>-<digest16>`: the only identifier an operator document may carry.

    Derived rather than chosen, which is what stops one identifier from meaning different bytes across
    restarts: changing anything in the document, a hash included, changes the identifier, and a caller
    still asking for the old one is refused as an unknown profile rather than served different bytes.
    """
    if OPERATOR_NAME.fullmatch(name) is None:
        raise ValueError(f"an operator model name matches {OPERATOR_NAME.pattern}, not {name!r}")
    return f"{OPERATOR_PREFIX}{name}-{operator_content_digest(document)[:_OPERATOR_DIGEST_LENGTH]}"


def operator_model_proc_path(sha256_hex: str) -> str:
    """Where an operator model-proc is stored and recorded: content-addressed under the operator root."""
    return f"{OPERATOR_MODEL_PROC_DIRECTORY}/{sha256_hex}.json"


def common_compatibility(profiles: Sequence[ModelProfile]) -> ModelCompatibility:
    """The runtime every committed profile declares itself compatible with: the pinned one.

    Read from the documents rather than repeated anywhere, so re-pinning the image stays one edit. An
    empty catalog is reported as its own state rather than as a disagreement, because telling an
    operator that documents which do not exist disagree sends them looking for a conflict.
    """
    declared = {profile.compatibility.model_dump_json() for profile in profiles}
    if not declared:
        raise ModelProfileError(
            "no committed profile document names a pinned runtime, so there is nothing to draft a "
            f"proposal against; commit one profile document under {profiles_directory()}"
        )
    if len(declared) != 1:
        raise ModelProfileError(
            "the committed profiles disagree about the pinned runtime; re-pin them together"
        )
    return ModelCompatibility.model_validate_json(declared.pop())


def validated_operator_profile(
    file_name: str, document_text: str, *, compatibility: ModelCompatibility
) -> ModelProfile:
    """Every check an operator document gets that needs nothing but the document itself.

    One function for discovery and for `make describe-model`, so a hand-written document gets the same
    refusals as a generated one and the command cannot write a document the server would refuse.
    `compatibility` is the pinned runtime, which the document must name: it reaches every result's
    lineage, so a document from before a re-pin, or a hand-written one, would otherwise report a
    runtime that is not the one running it.
    """
    try:
        document = json.loads(document_text)
        profile = ModelProfile.model_validate(document)
    except ValueError as error:
        # `ModelProfile` only: a speech document, or any other shape, is refused here.
        raise OperatorProfileError(
            f"the operator profile {file_name} is not a valid image model profile: {error}"
        ) from error
    problem = _operator_identity_problem(file_name, document, profile) or next(
        (found for check in _OPERATOR_DOCUMENT_CHECKS if (found := check(profile)) is not None),
        None,
    )
    if problem is None and profile.compatibility != compatibility:
        problem = (
            f"names the runtime {profile.compatibility.model_dump()}, not the pinned "
            f"{compatibility.model_dump()}; rerun `make describe-model`, which writes it under a new "
            "identifier"
        )
    if problem is not None:
        raise OperatorProfileError(f"the operator profile {file_name} {problem}")
    return profile


def _operator_identity_problem(
    file_name: str, document: Mapping[str, object], profile: ModelProfile
) -> str | None:
    if profile.pin != "operator_supplied":
        return f'records pin {profile.pin!r}; an operator document records "operator_supplied"'
    if _OPERATOR_ID.fullmatch(profile.profile_id) is None:
        return (
            f"names {profile.profile_id!r}; an operator identifier is "
            f"{OPERATOR_PREFIX}<name>-<{_OPERATOR_DIGEST_LENGTH} hex digits of its content digest>"
        )
    name = profile.profile_id[len(OPERATOR_PREFIX) : -(_OPERATOR_DIGEST_LENGTH + 1)]
    derived = operator_profile_id(name, document)
    if profile.profile_id != derived or file_name != f"{derived}{_DOCUMENT_SUFFIX}":
        return (
            f"names {profile.profile_id!r}, but its content digests to {derived}: a changed "
            f"document is a new profile, so it belongs at {derived}{_DOCUMENT_SUFFIX} with that "
            "profile_id, and callers select it by the new identifier"
        )
    if profile.model_proc is not None and profile.model_proc.path != operator_model_proc_path(
        profile.model_proc.sha256
    ):
        return (
            f"records its model-proc at {profile.model_proc.path}; an operator model-proc is stored "
            f"at {operator_model_proc_path(profile.model_proc.sha256)}"
        )
    return None


def _labels_problem(profile: ModelProfile) -> str | None:
    """A detector must name what it detects, from its own metadata or from a model-proc."""
    if (
        profile.role == "object_detection"
        and not profile.fingerprint.labels
        and profile.model_proc is None
    ):
        return (
            "is an object detector with neither fingerprint labels nor a model-proc, so nothing "
            "would name what it detects"
        )
    return None


def _sidecar_problem(profile: ModelProfile) -> str | None:
    """The sidecar the element reads by name, present where the network's model type needs it."""
    sidecars = [file_spec for file_spec in profile.files if file_spec.role == "metadata"]
    misnamed = [
        file_spec.path for file_spec in sidecars if PurePosixPath(file_spec.path).name != SIDECAR_NAME
    ]
    if misnamed:
        return (
            f"records a metadata sidecar at {misnamed[0]}; the inference element reads only "
            f"{SIDECAR_NAME} beside the network"
        )
    if profile.fingerprint.model_type in SIDECAR_MODEL_TYPES and not sidecars:
        return (
            f"declares model_type={profile.fingerprint.model_type}, which DL Streamer translates only "
            f"by reading {SIDECAR_NAME} beside the network, and records none: every call would report "
            "no detections"
        )
    return None


def threshold_problem(threshold: float | None) -> str | None:
    """A confidence floor is a finite number from 0 to 1, or absent where the element reads none."""
    if threshold is not None and not (isfinite(threshold) and 0.0 <= threshold <= 1.0):
        return f"records threshold {threshold!r}; a confidence threshold is finite and from 0 to 1"
    return None


#: The checks that need only the document. Checks needing a tool's own parser land with that tool.
_OPERATOR_DOCUMENT_CHECKS = (
    _labels_problem,
    _sidecar_problem,
    lambda profile: threshold_problem(profile.inference.threshold),
)


def operator_root_conflict(operator_root: Path, others: Mapping[str, Path]) -> str | None:
    """Why `operator_root` may not hold operator documents, or None where it may.

    It may not equal, contain or lie inside any of `others` or the profiles package: inside the cache
    it would serve documents from the place that holds only bytes, inside the workspace it would be
    writable through the tools, and overlapping the package it could pass for package data. One
    definition, for the server's configuration and for `make describe-model` alike.
    """
    root = operator_root.resolve()
    for name, other in {**others, "the profiles package": profiles_directory()}.items():
        resolved = other.resolve()
        if root == resolved or root in resolved.parents or resolved in root.parents:
            return f"must not equal, contain or lie inside {name}: {root} and {resolved}"
    return None


def _operator_entries(
    operator_root: Path, cache_root: Path, compatibility: ModelCompatibility
) -> Iterator[tuple[ModelProfile, ModelProfileResolver]]:
    for document in _operator_documents(operator_root):
        text = _operator_document_text(operator_root, document.name)
        profile = validated_operator_profile(document.name, text, compatibility=compatibility)
        _require_operator_bytes(document, profile, cache_root, operator_root)
        yield (
            profile,
            ModelProfileResolver.captured(
                text, manifest_path=document, cache_root=cache_root, model_proc_root=operator_root
            ),
        )


def _operator_documents(operator_root: Path) -> list[Path]:
    """Every `*.json` directly in the root, or a refusal where the root cannot be listed.

    Listed with `scandir` rather than `glob`, which on this Python returns nothing for a directory it
    cannot read: an unlistable root holding a broken document must not read as an empty one.
    """
    try:
        with os.scandir(operator_root) as entries:
            # A dot-prefixed name can never be a document (every identifier starts `operator.`), and
            # copy tools leave such files beside real ones, so they are passed over rather than refused.
            names = sorted(
                entry.name
                for entry in entries
                if entry.name.endswith(_DOCUMENT_SUFFIX) and not entry.name.startswith(".")
            )
    except OSError as error:
        raise OperatorProfileError(
            f"the operator profile root {operator_root} cannot be listed: {error}"
        ) from error
    return [operator_root / name for name in names]


def _operator_document_text(operator_root: Path, file_name: str) -> str:
    """The document's text, read from a descriptor opened under the operator root's path policy."""
    try:
        path = contained_regular_file(operator_root, file_name, kind="operator profile")
        with ExternalAssetVerifier.open_regular_file(path) as source:
            return source.read().decode("utf-8")
    except (OSError, ValueError) as error:
        raise OperatorProfileError(
            f"the operator profile {operator_root / file_name} is not a readable regular file "
            f"inside {operator_root}: {error}"
        ) from error


def _require_operator_bytes(
    document: Path, profile: ModelProfile, cache_root: Path, operator_root: Path
) -> None:
    """Every recorded file present at its recorded size, and the model-proc present; else name them."""
    problems = [
        _operator_file_problem(cache_root, file_spec.path, file_spec.size_bytes)
        for file_spec in profile.files
    ]
    if profile.model_proc is not None:
        problems.append(_operator_file_problem(operator_root, profile.model_proc.path, None))
    problems.append(_unrecorded_sidecar_problem(profile, cache_root))
    named = [problem for problem in problems if problem is not None]
    if named:
        raise OperatorProfileError(
            f"the operator profile {document} cannot be installed: {'; '.join(named)}"
        )


def _unrecorded_sidecar_problem(profile: ModelProfile, cache_root: Path) -> str | None:
    """A `SIDECAR_NAME` beside the network that the document does not record, or None.

    The element reads it by name whatever the document says, so it would choose post-processing from
    bytes the identifier does not pin and no call hashes. Checked for every `model_type`, because
    which values make the element read it is not proved, only that Ultralytics' `YOLO` does.
    """
    if any(file_spec.role == "metadata" for file_spec in profile.files):
        return None
    network = next(file_spec for file_spec in profile.files if file_spec.role == "network")
    sidecar = PurePosixPath(network.path).parent / SIDECAR_NAME
    if not (cache_root / sidecar).exists():
        return None
    return (
        f"{cache_root / sidecar} sits beside the network unrecorded, and the inference element reads "
        "it by name: rerun `make describe-model`, which records it, or remove it"
    )


def _operator_file_problem(root: Path, relative_path: str, size_bytes: int | None) -> str | None:
    try:
        path = contained_regular_file(root, relative_path, kind="model")
    except FileNotFoundError:
        return f"{root / relative_path} is absent"
    except (OSError, ValueError) as error:
        return f"{root / relative_path} is not usable ({error})"
    if size_bytes is not None and path.stat().st_size != size_bytes:
        return f"{root / relative_path} is not the recorded {size_bytes} bytes"
    return None
