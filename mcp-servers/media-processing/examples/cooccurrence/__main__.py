# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Serve the media tools with the example analysis profile installed, over either transport.

    MEDIA_MCP_TRANSPORT=stdio python -m examples.cooccurrence   # a local interactive client
    MEDIA_MCP_TRANSPORT=http  python -m examples.cooccurrence   # a client over Streamable HTTP

**This file exists because `python -m media_mcp` cannot register `detect_video_events`.** A tool is
registered only when its collaborators are supplied, the collaborator here is an analysis profile, and
production code never imports a profile package — so installing one means launching a root that
composes the server itself. This is the smallest correct one, and the shape to copy.

Three things it does that are easy to leave out, each of which was a real defect somewhere:

- **It reuses the production transport code** — `provision_context`, `build_server`, `report_ready` and
  `serve`, imported from `media_mcp` in the permitted direction. A root that reimplements the transport
  branch has to be fixed twice.
- **It honours the configured transport.** The demo root once read `MEDIA_MCP_TRANSPORT`, validated it,
  and then ran stdio unconditionally, so selecting `http` exited 0, bound nothing, and warned nobody.
- **It announces the profile it installed on stderr.** `media_mcp`'s own reporting walks the model cache
  and therefore cannot see an injected analysis profile, so without this line an operator's log says
  nothing about the one tool this root exists to add.

Configuration is the production entry point's, documented in `docs/using/setup.md`, plus two variables
of its own: `MEDIA_MCP_EXAMPLE_LABELS` names the two object classes to look for, defaulting to
`person,bicycle`, and `MEDIA_MCP_EXAMPLE_DETECTION_PROFILE` names the detector as `<id>@<version>`,
defaulting to `coco-detection-v1@1`. They live here rather than in `media_mcp.configuration` because a
profile package imports `media_mcp` and never the reverse — production configuration naming an example's
variable would invert exactly the dependency direction this file demonstrates.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from examples.cooccurrence.profile import (
    MODEL_PROFILE_ID,
    MODEL_PROFILE_VERSION,
    CooccurrenceProfile,
    CooccurrenceProfileError,
)
from examples.cooccurrence.reducer import CooccurrenceRule
from media_mcp.__main__ import report_ready
from media_mcp.composition import build_server, provision_context
from media_mcp.configuration import (
    MODEL_CACHE_ROOT,
    ConfigurationError,
    ServerConfiguration,
)
from media_mcp.mcp.http import serve
from media_mcp.mcp.server import EventAnalysisDependencies
from media_mcp.pipelines.gst_events import GstVideoEventAnalyzer
from media_mcp.pipelines.gst_support import InferenceThreads

LABELS = "MEDIA_MCP_EXAMPLE_LABELS"
DEFAULT_LABELS = "person,bicycle"
DETECTION_PROFILE = "MEDIA_MCP_EXAMPLE_DETECTION_PROFILE"


def configured_detector(environment: os._Environ[str] | dict[str, str]) -> tuple[str, int]:
    """The detection profile the operator named as `<id>@<version>`, or the committed default.

    Both halves are required, because a profile is selected by identifier *and* version everywhere
    else too; a bare identifier would leave the version to a guess.
    """
    value = environment.get(DETECTION_PROFILE)
    if not value:
        return MODEL_PROFILE_ID, MODEL_PROFILE_VERSION
    profile_id, separator, version = value.rpartition("@")
    if not (separator and profile_id and version.isdigit() and int(version) >= 1):
        raise ConfigurationError(f"{DETECTION_PROFILE} names a detection profile as <id>@<version>, not {value!r}")
    return profile_id, int(version)


def configured_rule(environment: os._Environ[str] | dict[str, str]) -> CooccurrenceRule:
    """The rule the operator asked for, or the default pair.

    Exactly two labels, because that is what this reducer decides over. A rule of one or of three is an
    operator error worth naming here: accepting it and silently ignoring the extras would produce events
    that do not mean what the configuration says.
    """
    labels = tuple(part.strip() for part in (environment.get(LABELS) or DEFAULT_LABELS).split(",") if part.strip())
    if len(labels) != 2:
        raise ConfigurationError(f"{LABELS} names exactly two comma-separated object classes, not {list(labels)}")
    if labels[0] == labels[1]:
        # A class co-occurring with itself is true of every frame the class appears in, so this rule
        # would report presence while claiming to report a pair. Refused rather than accepted, because
        # the events it produced would be well-formed and would not mean what the configuration says.
        raise ConfigurationError(f"{LABELS} names {labels[0]!r} twice, which would report presence rather than a pair")
    return CooccurrenceRule.over(labels[0], labels[1])


def installed_profile(
    environment: os._Environ[str] | dict[str, str],
    *,
    inference_threads: InferenceThreads,
    operator_root: Path | None = None,
) -> EventAnalysisDependencies:
    """The example profile, verified, with the analyzer that runs it.

    The cache root is the production variable rather than one of this package's own, because the model
    is a committed profile of this repository and `make prepare-models MODELS=ultralytics` puts it there. A profile
    package that admits assets of its *own* wants its own cache variable instead, defaulted to this one,
    so that one cache can hold both and neither package has to know about the other's. `operator_root`
    is the validated `MEDIA_MCP_OPERATOR_PROFILE_ROOT`, so an operator's detector can back the profile.
    """
    detector = configured_detector(environment)
    cache_root = environment.get(MODEL_CACHE_ROOT)
    if not cache_root:
        raise ConfigurationError(f"{MODEL_CACHE_ROOT} must name the verified model cache holding {detector[0]}")
    profile = CooccurrenceProfile.from_cache(
        Path(cache_root),
        configured_rule(environment),
        detector=detector,
        operator_root=operator_root,
    )
    return EventAnalysisDependencies(
        profiles={(profile.profile_id, profile.profile_version): profile},  # pyright: ignore[reportArgumentType]  # the protocol declares writable attributes; the frozen profile only offers them read-only, and the service only reads
        # No labels argument: the analyzer reads the vocabulary from the profile, which is what stops
        # one profile's label set from silently being applied to another's model.
        analyzer=GstVideoEventAnalyzer(inference_threads=inference_threads),
    )


def main() -> None:
    try:
        configuration = ServerConfiguration.from_environment(os.environ)
        event_analysis = installed_profile(
            os.environ,
            inference_threads=configuration.inference_threads,
            operator_root=configuration.operator_profile_root,
        )
    except (ConfigurationError, CooccurrenceProfileError, OSError, ValueError) as error:
        # Every way this startup can fail on an operator's input, reported the same way. stdout carries
        # the JSON-RPC stream, so a startup failure is reported on stderr only.
        print(f"media-mcp-example: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    for (profile_id, version), profile in sorted(event_analysis.profiles.items()):
        print(
            f"media-mcp-example: analysis profile installed: {profile_id}@{version} looking for {list(profile.labels)}",
            file=sys.stderr,
        )
    context = provision_context(configuration)
    server = build_server(configuration, event_analysis, execution_context=context)
    if configuration.transport == "http":
        report_ready(context, configuration.http)
        serve(server, configuration.http)
        return
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
