# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Assemble the server with its real media collaborators, independent of any transport.

This is the wiring: it serves nothing and contains no media, protocol, or policy logic — every one of
those already has an owner. It lives here rather than in `__main__.py` so that everything which needs
an assembled server reaches the same wiring: the stdio entry point, the HTTP entry point, and any
analysis-profile package's own composition root — `examples/cooccurrence` is the worked one. A second
copy of this function is the defect it exists to prevent, because a collaborator added to one copy is
a tool missing from the other transport.

The one decision it owns is which locally-modelled tools exist, because that is a property of the
wiring and of nothing else: the committed profile documents, and any operator documents in
`MEDIA_MCP_OPERATOR_PROFILE_ROOT`, say what a profile *is*, the model cache says which ones have bytes,
and the intersection is what gets a collaborator. Two consequences worth
knowing before changing anything here — a cache whose bytes are present at anything other than the
recorded size stops startup, and what was installed is announced on stderr. Startup does not read
content, so a file of the right length holding the wrong bytes starts a server and fails the call
that resolves it; that is the per-call hash's job and it is not redundant with this one.

Identity comes from configuration rather than from a tool argument, so a caller cannot claim to be
someone else by passing a different value.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import get_args

from media_mcp.artifacts.workspace import WorkspaceArtifactStore
from media_mcp.configuration import (
    MODEL_CACHE_ROOT,
    OPERATOR_PROFILE_ROOT,
    ConfigurationError,
    ServerConfiguration,
)
from media_mcp.execution import (
    LocalExecutionContext,
    LocalExecutionContextProvider,
    VerifiedIdentity,
)
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.inference.speed import SpeedBook
from media_mcp.mcp.server import (
    DetectionDependencies,
    EventAnalysisDependencies,
    InferenceDependencies,
    MediaAdapters,
    create_server,
)
from media_mcp.pipelines.capacity import MediaOperationCapacity
from media_mcp.pipelines.caption_image import CaptionDependencies
from media_mcp.pipelines.gst_audio import GstAudioExtractor
from media_mcp.pipelines.gst_chunk import GstVideoChunker
from media_mcp.pipelines.gst_clip import GstVideoClipper
from media_mcp.pipelines.gst_detections import GstImageDetector
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.pipelines.gst_frames import GstFrameSampler
from media_mcp.pipelines.gst_ocr import GstFrameRecogniser
from media_mcp.pipelines.gst_support import InferenceThreads
from media_mcp.pipelines.gst_tracks import GstTrackingAnalyzer
from media_mcp.pipelines.models import (
    InstalledProfiles,
    ModelProfile,
    ModelProfileError,
    OperatorProfileError,
    ProfileRole,
)
from media_mcp.pipelines.run_frame_ocr import FrameOcrDependencies
from media_mcp.pipelines.track_objects import TrackingModels
from media_mcp.pipelines.tracks import ReidWeightsOverride
from media_mcp.pipelines.transcribe_audio import TranscriptionDependencies
from media_mcp.sources.workspace import WorkspaceSourceResolver


def provision_context(configuration: ServerConfiguration) -> LocalExecutionContext:
    """Mint the execution context the configured identity and workspace describe.

    Separate from `build_server` only so a caller that needs the minted workspace identifier can hold
    it, rather than reconstructing this wiring beside the one definition of it.
    """
    return LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id=configuration.principal_id, tenant_id=configuration.tenant_id),
        configuration.workspace_root,
    )


def installed_profiles(cache_root: Path | None, operator_root: Path | None = None) -> InstalledProfiles:
    """The committed profiles whose bytes are present in `cache_root`, or none where there is no cache.

    This is where the discriminating rule becomes a startup outcome. Bytes absent means the profile is
    not installed, which is normal: a deployment that serves only media mechanics configures no cache
    at all. Bytes present at the wrong size, one file of a pair, or a path policy violation are an
    operator error, and `ConfigurationError` is how it stops the process — the server factory
    registers a tool only when its collaborators are supplied and there is no runtime "tool
    unavailable" path, so a disagreeing cache that merely skipped registration would advertise nothing
    and explain nothing. Content is not read here; a file of the recorded length holding the wrong
    bytes is caught per call by the resolver's hash instead.

    Discovery fails for two different reasons and each names its own subject — the cached bytes of a
    profile, or an invalid committed document, which is package data and therefore a defect in this
    repository rather than in a deployment. So the prefix names the operation and never the cache-root
    variable: sending an operator to check their configuration for a packaging defect wastes the one
    piece of information the message had.

    An operator profile is the third subject, and the one place the message does name a variable:
    the document and its bytes are the operator's, so `MEDIA_MCP_OPERATOR_PROFILE_ROOT` is exactly
    where they have to look. Configuration has already refused an operator root with no cache root.
    """
    if cache_root is None:
        return InstalledProfiles(())
    try:
        return InstalledProfiles.discover(cache_root, operator_root)
    except OperatorProfileError as error:
        raise ConfigurationError(f"local model profile discovery failed in {OPERATOR_PROFILE_ROOT}: {error}") from error
    except ModelProfileError as error:
        raise ConfigurationError(f"local model profile discovery failed: {error}") from error


def detection_dependencies(
    installed: InstalledProfiles,
    inference_threads: InferenceThreads = InferenceThreads(),
) -> DetectionDependencies | None:
    """`detect_objects`' collaborators, or None where no detection profile is installed.

    One resolver per installed profile, keyed by identity *and* version, so a re-cut profile is a new
    entry rather than a silent substitution — and several profiles register the one tool rather than
    one tool each. A profile of another role is not a detection profile however present its bytes are.
    """
    resolvers = installed.resolvers_for_role("object_detection")
    if not resolvers:
        return None
    return DetectionDependencies(
        profiles=resolvers,
        detector=GstImageDetector(inference_threads=inference_threads),
    )


def frame_ocr_dependencies(
    installed: InstalledProfiles,
    inference_threads: InferenceThreads = InferenceThreads(),
) -> FrameOcrDependencies | None:
    """`run_frame_ocr`'s collaborators, or None where no text recognition profile is installed.

    Keyed by identity and version as `detection_dependencies` is, and for the same reason. A text
    detector is not a recogniser however present its bytes are: the role selects.
    """
    resolvers = installed.resolvers_for_role("text_recognition")
    if not resolvers:
        return None
    return FrameOcrDependencies(
        profiles=resolvers,
        recogniser=GstFrameRecogniser(inference_threads=inference_threads),
    )


def tracking_dependencies(
    installed: InstalledProfiles,
    configuration: ServerConfiguration,
    reid_override: ReidWeightsOverride | None = None,
) -> TrackingModels | None:
    """`track_objects`' collaborators, or None unless a pose and a re-ID profile are both installed.

    Both roles, because the tool always runs both models: the re-ID vectors drive association whether
    or not a caller asks for them. A deployment's re-ID override with nothing installed to override
    stops startup rather than quietly registering nothing, since the operator asked for tracking.
    """
    pose = installed.resolvers_for_role("pose_estimation")
    reid = installed.resolvers_for_role("person_reidentification")
    if not pose or not reid:
        if reid_override is not None:
            raise ConfigurationError(
                "a re-identification override is configured, but track_objects needs an installed "
                "pose_estimation and person_reidentification profile"
            )
        return None
    return TrackingModels(
        detection_profiles=pose,
        reid_profiles=reid,
        analyzer=GstTrackingAnalyzer(inference_threads=configuration.inference_threads),
        reid_override=reid_override,
        feature_interval=configuration.tracking_feature_interval,
    )


def report_installed_profiles(installed: InstalledProfiles) -> None:
    """Announce the installed profiles on stderr, where the JSON-RPC stream is not.

    A server whose model-backed tools are silently missing is the failure this reporting exists to
    replace: the operator's evidence used to be an absent tool in a listing. Announced for every
    transport, because a stdio deployment can be half-configured exactly as an HTTP one can.
    """
    announced = [_announced(profile) for role in get_args(ProfileRole) for profile in installed.for_role(role)]
    if not announced:
        print(
            f"media-mcp: no local model profile is installed; set {MODEL_CACHE_ROOT} to a verified cache holding one",
            file=sys.stderr,
        )
        return
    print(f"media-mcp: model profiles installed: {', '.join(announced)}", file=sys.stderr)


def _announced(profile: ModelProfile) -> str:
    """One profile as the startup line names it, saying so where nobody here reviewed it."""
    qualifiers = [profile.role]
    if profile.pin == "operator_supplied":
        qualifiers += ["operator-supplied", "not reviewed by this repository"]
    return f"{profile.profile_id}@{profile.profile_version} ({', '.join(qualifiers)})"


def build_server(
    configuration: ServerConfiguration,
    event_analysis: EventAnalysisDependencies | None = None,
    *,
    execution_context: LocalExecutionContext | None = None,
    tracking: ReidWeightsOverride | None = None,
):
    """Assemble the server the configuration describes, with real media collaborators.

    `event_analysis` is supplied by whoever installs analysis profiles. It is a parameter rather
    than something read from configuration here because profiles live in their own packages, and
    production code never imports one.

    `tracking` is a deployment's replacement for the installed re-ID profile's weights, such as a
    model fine-tuned for one event. It arrives the way `event_analysis` does, from the composition
    root that admitted those bytes, because production code never imports a deployment's own package; a request
    can never choose it. `track_objects` itself is registered from the installed profiles alone.

    `execution_context` defaults to a freshly minted one, which is what every deployment wants: the
    workspace identifier is minted per process and no tool returns it. A caller passes one only when
    it needs to know the identifier the server is serving.
    """
    context = execution_context or provision_context(configuration)
    # Discovery reads the committed documents and stats the cache here rather than lazily:
    # misconfiguration must raise at construction, and a profile registry cannot be keyed without it.
    installed = installed_profiles(configuration.model_cache_root, configuration.operator_profile_root)
    # One book for both hosted tools, so the resource and the deadlines read the same measurements.
    speed = SpeedBook(configuration.speed_file)
    report_installed_profiles(installed)
    source_resolver = (
        WorkspaceSourceResolver()
        if configuration.max_source_bytes is None
        else WorkspaceSourceResolver(max_source_bytes=configuration.max_source_bytes)
    )
    return create_server(
        execution_context=context,
        source_resolver=source_resolver,
        media_discoverer=GstPbutilsMediaDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(
            retention_seconds=configuration.idempotency_retention_seconds,
            max_terminal_records=configuration.idempotency_max_records,
        ),
        media_adapters=MediaAdapters(
            audio_extractor=GstAudioExtractor(),
            frame_sampler=GstFrameSampler(),
            video_clipper=GstVideoClipper(),
            video_chunker=GstVideoChunker(),
        ),
        # One gate for the whole server, sized per deployment: a dedicated live-analysis service runs
        # several lanes at once while one shared with an interactive client stays at the default.
        media_capacity=MediaOperationCapacity(configuration.media_capacity),
        inference=InferenceDependencies(
            warm_up=configuration.inference_warm_up,
            event_analysis=event_analysis,
            detection=detection_dependencies(installed, configuration.inference_threads),
            # The configured endpoint reaching the factory is what makes a hosted-model tool
            # registrable at all; the factory then gates each such tool on the capability it needs, so
            # an endpoint serving vision but not speech advertises the vision tools alone.
            transcription=(
                None
                if configuration.inference_endpoint is None
                else TranscriptionDependencies(
                    endpoint=configuration.inference_endpoint,
                    speed=speed,
                    deadlines=configuration.deadline_policy,
                )
            ),
            # A configured endpoint always names a vision model — the configuration boundary refuses
            # one without it — so this is the only gate `caption_image` needs.
            caption=(
                None
                if configuration.inference_endpoint is None
                else CaptionDependencies(
                    endpoint=configuration.inference_endpoint,
                    concurrency=configuration.caption_concurrency,
                    profile_concurrency=configuration.caption_profile_concurrency,
                    speed=speed,
                    deadlines=configuration.deadline_policy,
                )
            ),
            frame_ocr=frame_ocr_dependencies(installed, configuration.inference_threads),
            tracking=tracking_dependencies(installed, configuration, tracking),
        ),
    )
