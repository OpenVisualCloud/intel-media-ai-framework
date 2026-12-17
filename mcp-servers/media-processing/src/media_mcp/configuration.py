# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The server's configuration boundary: environment in, validated values out.

Everything a deployed server needs that a caller may never supply — the workspace it serves, the
identity it runs as, the source ceiling, the model cache, and the inference endpoint — arrives here and
is checked before anything is built. Two reasons that ordering matters:

- **A misconfiguration must fail at startup, not at the first tool call.** A workspace root that does
  not exist would otherwise surface as a source failure and read like a caller error.
- **The paired settings mirror the server factory's dependency gating.** The factory registers a tool
  only when its collaborators are supplied, so a half-configured endpoint is a configuration error
  rather than a silently missing tool.

What this boundary deliberately does **not** decide is which local model profiles exist. A committed
profile document is package data — a contract the code enforces — so one path names the cache holding
bytes and nothing here names a document. The one optional addition is the operator profile root, a
directory of the operator's own documents; this boundary checks only where it sits. `media_mcp.composition`
intersects the documents with the cache and owns what a disagreement means.

Tool arguments never carry any of these values: they are the deployment's to set, not the caller's to
claim.
"""

from __future__ import annotations

import os
import socket
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Literal

from media_mcp.artifacts.workspace import ARTIFACT_STORE_DIRECTORY, PROVENANCE_DIRECTORY
from media_mcp.contracts.caption import MAX_CAPTION_TIMEOUT_SECONDS
from media_mcp.idempotency.memory import (
    DEFAULT_MAX_TERMINAL_RECORDS,
    DEFAULT_RETENTION_SECONDS,
)
from media_mcp.inference.endpoint import (
    DEFAULT_TRANSCRIBE_PROFILE,
    PROFILE_NAME_PATTERN,
    HostedModel,
    InferenceEndpoint,
)
from media_mcp.inference.speed import DeadlinePolicy
from media_mcp.pipelines.capacity import DEFAULT_MEDIA_CAPACITY
from media_mcp.pipelines.gst_support import InferenceThreads
from media_mcp.pipelines.models import operator_root_conflict
from media_mcp.pipelines.tracks import DEFAULT_FEATURE_INTERVAL, FEATURE_INTERVALS

WORKSPACE_ROOT = "MEDIA_MCP_WORKSPACE_ROOT"
PRINCIPAL_ID = "MEDIA_MCP_PRINCIPAL_ID"
TENANT_ID = "MEDIA_MCP_TENANT_ID"
MAX_SOURCE_BYTES = "MEDIA_MCP_MAX_SOURCE_BYTES"
MODEL_CACHE_ROOT = "MEDIA_MCP_MODEL_CACHE_ROOT"
OPERATOR_PROFILE_ROOT = "MEDIA_MCP_OPERATOR_PROFILE_ROOT"
MEDIA_CAPACITY = "MEDIA_MCP_MEDIA_CAPACITY"
CAPTION_CONCURRENCY = "MEDIA_MCP_CAPTION_CONCURRENCY"
IDEMPOTENCY_RETENTION_SECONDS = "MEDIA_MCP_IDEMPOTENCY_RETENTION_SECONDS"
IDEMPOTENCY_MAX_RECORDS = "MEDIA_MCP_IDEMPOTENCY_MAX_RECORDS"
INFERENCE_THREADS = "MEDIA_MCP_INFERENCE_THREADS"
TRACKING_FEATURE_INTERVAL = "MEDIA_MCP_TRACKING_FEATURE_INTERVAL"
INFERENCE_BASE_URL = "MEDIA_MCP_INFERENCE_BASE_URL"
INFERENCE_API_KEY = "MEDIA_MCP_INFERENCE_API_KEY"
INFERENCE_VISION_MODEL = "MEDIA_MCP_INFERENCE_VISION_MODEL"
INFERENCE_TRANSCRIBE_MODEL = "MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL"
INFERENCE_TRANSCRIBE_PROFILE = "MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILE"
INFERENCE_VISION_PROFILES = "MEDIA_MCP_INFERENCE_VISION_PROFILES"
DEADLINE_FACTOR = "MEDIA_MCP_DEADLINE_FACTOR"
DEADLINE_SLACK_SECONDS = "MEDIA_MCP_DEADLINE_SLACK_SECONDS"
DEADLINE_FLOOR_SECONDS = "MEDIA_MCP_DEADLINE_FLOOR_SECONDS"
DEADLINE_CEILING_SECONDS = "MEDIA_MCP_DEADLINE_CEILING_SECONDS"
INFERENCE_TRANSCRIBE_PROFILES = "MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILES"
INFERENCE_TIMEOUT_SECONDS = "MEDIA_MCP_INFERENCE_TIMEOUT_SECONDS"
INFERENCE_WARMUP = "MEDIA_MCP_INFERENCE_WARMUP"
TRANSPORT = "MEDIA_MCP_TRANSPORT"
HTTP_HOST = "MEDIA_MCP_HTTP_HOST"
HTTP_PORT = "MEDIA_MCP_HTTP_PORT"
HTTP_ALLOWED_HOSTS = "MEDIA_MCP_HTTP_ALLOWED_HOSTS"
HTTP_ALLOWED_ORIGINS = "MEDIA_MCP_HTTP_ALLOWED_ORIGINS"
DEFAULT_PRINCIPAL_ID = "developer"
DEFAULT_TENANT_ID = "local"
DEFAULT_HTTP_HOST = "127.0.0.1"
DEFAULT_HTTP_PORT = 8765
HTTP_PATH = "/mcp"
TRANSPORTS = ("stdio", "http")
# A credential is sent to this URL, so the scheme is a security property and not a format
# preference. Anything else must fail before a request can carry a key.
_ALLOWED_INFERENCE_SCHEMES = ("https://", "http://")
# What makes a value a URL rather than a name, whatever its scheme. Used to refuse one where a
# capability alias belongs; the scheme check above is the positive form of the same question.
_URL_SCHEME_SEPARATOR = "://"


class ConfigurationError(RuntimeError):
    """A startup failure in the operator's configuration, never a caller's request."""


Transport = Literal["stdio", "http"]


@dataclass(frozen=True)
class HttpTransport:
    """Where the HTTP transport binds, and which callers the SDK will answer there.

    `allowed_hosts` and `allowed_origins` are the DNS-rebinding defense, and both are **exact
    matches including the port**: a server that lists `127.0.0.1:8765` answers `421` to a client
    that dialed `localhost:8765`. They are configuration rather than a derived value because the
    name a client dials is not knowable from the bind address — a container binds `0.0.0.0` and the
    caller reaches it by a published port or a service name — and guessing wrong fails closed.
    """

    host: str
    port: int
    allowed_hosts: tuple[str, ...]
    allowed_origins: tuple[str, ...]
    path: str = HTTP_PATH


@dataclass(frozen=True)
class ServerConfiguration:
    workspace_root: Path
    principal_id: str
    tenant_id: str
    # Left as None so the source resolver's own documented ceiling applies rather than a second copy
    # of that figure living here.
    max_source_bytes: int | None
    # The one setting the whole local model path needs. A profile document is package data rather than
    # configuration, so this names the cache holding bytes and nothing else; `media_mcp.composition`
    # intersects the committed documents with what is present here.
    model_cache_root: Path | None
    # The operator's own profile documents, outside the package. Optional, and unset changes nothing.
    # Refused without a cache root and wherever it overlaps the cache, the workspace or the package.
    operator_profile_root: Path | None
    # How many media operations run at once on this server. One per deployment rather than per
    # tool, because every pipeline-starting tool admits through the same gate.
    media_capacity: int
    # How many images of one caption_image call are in flight to the vision endpoint at once. 1, the
    # default, sends them one after another; more lets a batching or replicated endpoint work in parallel.
    caption_concurrency: int
    # The same per vision model profile name, for a model that cannot take the default.
    caption_profile_concurrency: Mapping[str, int]
    # How a hosted call's deadline follows from the chosen model's measured speed on this machine.
    deadline_policy: DeadlinePolicy
    # Where those measurements are kept across restarts: inside the workspace, which is always writable.
    speed_file: Path
    # How long a terminal result replays after its last use, and how many are kept at once.
    idempotency_retention_seconds: float
    idempotency_max_records: int
    # CPU inference threads per model role. Empty by default, which leaves every inference element
    # exactly as it was built before this setting existed.
    inference_threads: InferenceThreads
    # Every how many analysed frames `track_objects` measures torso colour and re-detects its
    # camera-motion corners: 1, 2 or 3, the range that was measured.
    tracking_feature_interval: int
    # Left as None where no endpoint is configured, so a deployment that serves only media mechanics
    # is a valid one rather than a broken one. The server factory gates the model-backed tools on it.
    inference_endpoint: InferenceEndpoint | None
    # Whether each hosted model is measured once at startup, so its first call has a measured deadline.
    inference_warm_up: bool
    # Always resolved, whichever transport is selected, so a stdio deployment carrying a malformed
    # port still fails at startup instead of the next time somebody switches transport.
    transport: Transport
    http: HttpTransport

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "ServerConfiguration":
        workspace_root = _directory(environment, WORKSPACE_ROOT, required=True, writable=True)
        _require_writable_artifact_store(workspace_root)
        model_cache_root = _optional_directory(environment, MODEL_CACHE_ROOT)
        endpoint = _inference_endpoint(environment)
        caption_concurrency, caption_profile_concurrency = _caption_concurrency(environment, endpoint)
        return cls(
            workspace_root=workspace_root,
            principal_id=environment.get(PRINCIPAL_ID) or DEFAULT_PRINCIPAL_ID,
            tenant_id=environment.get(TENANT_ID) or DEFAULT_TENANT_ID,
            max_source_bytes=_positive_integer(environment, MAX_SOURCE_BYTES),
            model_cache_root=model_cache_root,
            operator_profile_root=_operator_profile_root(
                environment, model_cache_root=model_cache_root, workspace_root=workspace_root
            ),
            media_capacity=_positive_integer(environment, MEDIA_CAPACITY) or DEFAULT_MEDIA_CAPACITY,
            caption_concurrency=caption_concurrency,
            caption_profile_concurrency=caption_profile_concurrency,
            deadline_policy=_deadline_policy(environment),
            speed_file=workspace_root / ".media-mcp" / "inference-speed.json",
            idempotency_retention_seconds=_positive_number(environment, IDEMPOTENCY_RETENTION_SECONDS)
            or DEFAULT_RETENTION_SECONDS,
            idempotency_max_records=_positive_integer(environment, IDEMPOTENCY_MAX_RECORDS)
            or DEFAULT_MAX_TERMINAL_RECORDS,
            inference_threads=_inference_threads(environment),
            tracking_feature_interval=_tracking_feature_interval(environment),
            inference_endpoint=endpoint,
            inference_warm_up=_switch(environment, INFERENCE_WARMUP),
            transport=_transport(environment),
            http=_http_transport(environment),
        )


def _directory(environment: Mapping[str, str], name: str, *, required: bool, writable: bool = False) -> Path:
    value = environment.get(name)
    if not value:
        if required:
            raise ConfigurationError(f"{name} must name an existing directory")
        raise ConfigurationError(f"{name} is unset")
    path = Path(value)
    if not path.is_dir():
        raise ConfigurationError(f"{name} is not a directory: {value}")
    # Checked here because every artifact-producing tool writes beneath the workspace root, so a root
    # this process cannot write is a deployment that cannot do its job. Left unchecked, the first
    # symptom was ARTIFACT_WRITE_FAILED on a tool call, which reads like the caller's fault rather
    # than the container user it actually is — measured under rootless Docker, where the image's own
    # uid maps to a subuid owning nothing in a bind-mounted workspace. The uid is named because it is
    # the value an operator has to change, and nothing else in the message would point at it.
    if writable and not os.access(path, os.W_OK):
        raise ConfigurationError(f"{name} is not writable by uid {os.geteuid()}: {value}")
    return path.resolve()


def _require_writable_artifact_store(workspace_root: Path) -> None:
    """Refuse a workspace whose artifact store already holds a folder this process cannot write.

    A writable root is not enough. Docker creates a missing bind-mount source itself, owned by the
    daemon's user, so a demo UI that mounted `artifacts/frames` on a rootful daemon left root-owned
    `artifacts/` and `artifacts/frames/` under a root the operator owns. Every frame then failed with a
    retryable ARTIFACT_WRITE_FAILED while the server reported healthy, and nothing said why. Such a
    folder sits at the top of the store, so the store and the folders directly in it (and in its
    `.provenance/`) are checked; any folder created later is this process's own.
    """
    store = workspace_root / ARTIFACT_STORE_DIRECTORY
    pending = [store]
    while pending:
        folder = pending.pop(0)
        if not folder.is_dir() or folder.is_symlink():
            continue
        if not os.access(folder, os.W_OK | os.X_OK) or not os.access(folder, os.R_OK):
            relative = folder.relative_to(workspace_root)
            raise ConfigurationError(
                f"{WORKSPACE_ROOT}/{relative} is not writable by uid {os.geteuid()}, so no artifact can be "
                "saved there. Another user owns it, typically a folder Docker created for a bind mount; "
                "give the workspace to the user this server runs as (on the host: "
                "sudo chown -R <that uid>:<its gid> <the workspace>), then start the server again"
            )
        if folder in (store, store / PROVENANCE_DIRECTORY):
            pending.extend(sorted(child for child in folder.iterdir() if child.is_dir()))


def _optional_directory(environment: Mapping[str, str], name: str) -> Path | None:
    """A directory the deployment may leave unset, but may not name wrongly.

    Unset is a valid deployment with fewer tools, so it returns None. A value that is not a directory
    is an operator error reported here, at startup, rather than at the first tool call: the tools it
    would have turned on are registered from what this path holds.
    """
    if not environment.get(name):
        return None
    return _directory(environment, name, required=True)


def _operator_profile_root(
    environment: Mapping[str, str], *, model_cache_root: Path | None, workspace_root: Path
) -> Path | None:
    """The operator root, refused where its documents could be confused with another tree's files.

    Without a cache root an operator document describes nothing, since its files are cache-relative.
    Overlap is refused in both directions and for three trees: a root inside the cache would serve
    documents from the place that must hold only bytes, one inside the workspace is writable through
    the tools, and one overlapping the package would let an operator document pass for package data.
    """
    operator_root = _optional_directory(environment, OPERATOR_PROFILE_ROOT)
    if operator_root is None:
        return None
    if model_cache_root is None:
        raise ConfigurationError(
            f"{OPERATOR_PROFILE_ROOT} needs {MODEL_CACHE_ROOT}: an operator profile records cache-relative files"
        )
    # Listable as well as a directory: a root this process cannot read would otherwise install nothing
    # and say nothing, however broken the documents in it are.
    if not os.access(operator_root, os.R_OK | os.X_OK):
        raise ConfigurationError(
            f"{OPERATOR_PROFILE_ROOT} is not readable and listable by uid {os.geteuid()}: {operator_root}"
        )
    conflict = operator_root_conflict(
        operator_root, {MODEL_CACHE_ROOT: model_cache_root, WORKSPACE_ROOT: workspace_root}
    )
    if conflict is not None:
        raise ConfigurationError(f"{OPERATOR_PROFILE_ROOT} {conflict}")
    return operator_root


def _positive_integer(environment: Mapping[str, str], name: str) -> int | None:
    if name not in environment:
        return None
    try:
        value = int(environment[name])
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a positive integer") from error
    if value <= 0:
        raise ConfigurationError(f"{name} must be a positive integer")
    return value


def _positive_number(environment: Mapping[str, str], name: str) -> float | None:
    """A finite positive number of seconds, or None where unset.

    `float` parses `nan` and `inf`, and neither is a bound: NaN fails every comparison, so a retention
    period of NaN expires every record at once, and infinity is no deadline at all.
    """
    if name not in environment:
        return None
    try:
        value = float(environment[name])
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a positive number of seconds") from error
    if not isfinite(value) or value <= 0:
        raise ConfigurationError(f"{name} must be a positive number of seconds")
    return value


def _inference_threads(environment: Mapping[str, str]) -> InferenceThreads:
    """Per-role inference threads, checked against the closed role set before anything is built.

    Blank is unset, as for the other list-shaped settings, because a shell and a Compose file export
    an empty value and an unset one alike.
    """
    try:
        return InferenceThreads.parse(environment.get(INFERENCE_THREADS) or "")
    except ValueError as error:
        raise ConfigurationError(f"{INFERENCE_THREADS} {error}") from error


def _tracking_feature_interval(environment: Mapping[str, str]) -> int:
    """One of the measured intervals, or the default where unset or blank."""
    text = (environment.get(TRACKING_FEATURE_INTERVAL) or "").strip()
    if not text:
        return DEFAULT_FEATURE_INTERVAL
    allowed = ", ".join(str(value) for value in FEATURE_INTERVALS)
    if not text.isdigit() or int(text) not in FEATURE_INTERVALS:
        raise ConfigurationError(f"{TRACKING_FEATURE_INTERVAL} must be one of {allowed}")
    return int(text)


def _inference_base_url(environment: Mapping[str, str]) -> str:
    value = environment.get(INFERENCE_BASE_URL) or ""
    if not value.startswith(_ALLOWED_INFERENCE_SCHEMES):
        raise ConfigurationError(f"{INFERENCE_BASE_URL} must be an http:// or https:// URL: {value!r}")
    return value


def _transcribe_profile(environment: Mapping[str, str]) -> str:
    """The capability alias every transcript reports, validated because this is where that happens.

    Not part of the paired validation below: an unset alias is not a half-configured deployment, it is
    one that has not renamed the capability, and the endpoint's own default is a truthful value rather
    than a placeholder. A blank value reads as unset for the same reason an empty one does — a shell
    exports both the same way — instead of reaching a consumer as an alias made of spaces.

    A URL is refused. This value is published as `execution.model_profile` in every transcript result,
    under a description promising a capability name and never a URL or a raw model identifier, which is
    the boundary the single model-access layer draws; an endpoint address pasted here would publish
    the gateway to every consumer of a stored transcript. Only the URL half is mechanically decidable, so it is the
    half that is checked.
    """
    value = (environment.get(INFERENCE_TRANSCRIBE_PROFILE) or "").strip()
    if not value:
        return DEFAULT_TRANSCRIBE_PROFILE
    if _URL_SCHEME_SEPARATOR in value:
        raise ConfigurationError(f"{INFERENCE_TRANSCRIBE_PROFILE} must be a capability name, never a URL: {value!r}")
    if not PROFILE_NAME_PATTERN.fullmatch(value):
        # It is offered as the model's name, so it must be one a caller can send back as options.model_profile.
        raise ConfigurationError(
            f"{INFERENCE_TRANSCRIBE_PROFILE} must be lowercase letters, digits, '.', '_' or '-', at most 64: {value!r}"
        )
    return value


def _caption_concurrency(
    environment: Mapping[str, str], endpoint: InferenceEndpoint | None
) -> tuple[int, dict[str, int]]:
    """Images in flight per caption batch: a default, and `name=count` for vision models that differ.

    `32` sets every model; `32,qwen3-vl=2` sets one model apart; a list naming only models leaves the
    default at 1. A name must be one of the configured vision models, so a typo stops startup instead of
    silently running a large model at the small one's concurrency. Read the way the model lists are: spaces
    around a comma or `=` are ignored, and an empty entry, a name given twice, or two defaults stop startup
    rather than one silently replacing the other.
    """
    raw = (environment.get(CAPTION_CONCURRENCY) or "").strip()
    if not raw:
        return 1, {}
    default: int | None = None
    per_profile: dict[str, int] = {}
    known = {choice.name for choice in endpoint.vision_choices} if endpoint is not None else set()
    for entry in (part.strip() for part in raw.split(",")):
        name, separator, count = (part.strip() for part in entry.rpartition("="))
        # ASCII only: str.isdigit() also accepts digits such as "²", which int() then cannot read.
        if not (count.isascii() and count.isdigit()) or int(count) < 1 or (separator and not name):
            raise ConfigurationError(
                f"{CAPTION_CONCURRENCY} entries must be a count or name=count, counts at least 1: {entry!r}"
            )
        if not separator:
            if default is not None:
                raise ConfigurationError(f"{CAPTION_CONCURRENCY} gives more than one count for every model: {raw!r}")
            default = int(count)
        elif name not in known:
            raise ConfigurationError(f"{CAPTION_CONCURRENCY} names {name!r}, which is not a configured vision model")
        elif name in per_profile:
            raise ConfigurationError(f"{CAPTION_CONCURRENCY} names {name!r} twice")
        else:
            per_profile[name] = int(count)
    return (1 if default is None else default), per_profile


def _switch(environment: Mapping[str, str], name: str) -> bool:
    """`1` or `0` (also `true`/`false`, `yes`/`no`), off when unset; anything else stops startup."""
    raw = (environment.get(name) or "").strip().lower()
    if raw in ("", "0", "false", "no"):
        return False
    if raw in ("1", "true", "yes"):
        return True
    raise ConfigurationError(f"{name} must be 1 or 0: {raw!r}")


def _deadline_policy(environment: Mapping[str, str]) -> DeadlinePolicy:
    """`clamp(factor * predicted + slack, floor, ceiling)`, each part settable, the defaults otherwise.

    The ceiling cannot exceed what a caller may ask for (`timeout_seconds`), so a computed deadline is never
    one a caller could not have requested itself.
    """
    defaults = DeadlinePolicy()
    values = {}
    for name, field_name in (
        (DEADLINE_FACTOR, "factor"),
        (DEADLINE_SLACK_SECONDS, "slack_seconds"),
        (DEADLINE_FLOOR_SECONDS, "floor_seconds"),
        (DEADLINE_CEILING_SECONDS, "ceiling_seconds"),
    ):
        raw = (environment.get(name) or "").strip()
        if not raw:
            values[field_name] = getattr(defaults, field_name)
            continue
        try:
            value = float(raw)
        except ValueError as error:
            raise ConfigurationError(f"{name} must be a number: {raw!r}") from error
        if not isfinite(value) or value < 0:
            raise ConfigurationError(f"{name} must be a finite number, not negative: {raw!r}")
        values[field_name] = value
    if values["ceiling_seconds"] > MAX_CAPTION_TIMEOUT_SECONDS:
        raise ConfigurationError(f"{DEADLINE_CEILING_SECONDS} must be at most {MAX_CAPTION_TIMEOUT_SECONDS}")
    try:
        return DeadlinePolicy(**values)
    except ValueError as error:
        raise ConfigurationError(
            f"the deadline settings contradict each other ({DEADLINE_FACTOR} at least 1, {DEADLINE_FLOOR_SECONDS} "
            f"at least 1 and at most {DEADLINE_CEILING_SECONDS}): {error}"
        ) from error


def _model_profiles(environment: Mapping[str, str], name: str) -> tuple[HostedModel, ...]:
    """Parse one list of selectable models: comma-separated `name=model`, the first being the default.

    Every name is the operator's: nothing here derives one from a model identifier, so a name stays the
    same across re-installs and a new model cannot be offered until someone names it. Names are checked
    against `PROFILE_NAME_PATTERN` because they are published in tool descriptions and in every result's
    lineage; a model identifier is checked only for not being a URL, because the gateway owns its syntax.
    """
    raw = (environment.get(name) or "").strip()
    if not raw:
        return ()
    profiles: list[HostedModel] = []
    for entry in raw.split(","):
        profile_name, separator, model = (part.strip() for part in entry.strip().partition("="))
        if not separator or not profile_name or not model:
            raise ConfigurationError(f"{name} entries must be name=model, separated by commas: {entry.strip()!r}")
        if not PROFILE_NAME_PATTERN.fullmatch(profile_name):
            raise ConfigurationError(
                f"{name} names must be lowercase letters, digits, '.', '_' or '-', at most 64: {profile_name!r}"
            )
        if _URL_SCHEME_SEPARATOR in model or "=" in model:
            raise ConfigurationError(f"{name} must name a model the gateway serves, never a URL: {model!r}")
        if any(profile.name == profile_name for profile in profiles):
            raise ConfigurationError(f"{name} names {profile_name!r} twice")
        profiles.append(HostedModel(profile_name, model))
    return tuple(profiles)


def _default_model(environment: Mapping[str, str], profiles: tuple[HostedModel, ...], single: str) -> str | None:
    """The capability's default model: the first listed profile's, or the single-model setting's.

    Both may be set, so an installer can keep writing the single-model setting for older readers, but only
    when they agree: a single model that differs from the first listed one leaves two answers to "which
    model answers when the caller names none", and the server would silently pick one.
    """
    configured = (environment.get(single) or "").strip() or None
    if not profiles:
        return configured
    if configured is not None and configured != profiles[0].model:
        raise ConfigurationError(
            f"{single} must be empty or the first model of the list ({profiles[0].model!r}), not {configured!r}"
        )
    return profiles[0].model


def _inference_endpoint(environment: Mapping[str, str]) -> InferenceEndpoint | None:
    """Resolve the endpoint, or None where this deployment serves no hosted model.

    The base URL and a vision model are required together for the same reason the model profile's
    two settings are: a half-configured endpoint would defer its failure to the first tool call, where
    it reads like a model outage rather than the operator error it is. Speech is genuinely optional,
    because a gateway may not serve it at all.

    A vision model comes from `INFERENCE_VISION_MODEL` or from the list `INFERENCE_VISION_PROFILES`, and
    speech likewise. A list names every model a caller may choose; the single setting is the one-model
    deployment that predates the lists, and keeps its lineage exactly.
    """
    configured = [
        name
        for name in (
            INFERENCE_BASE_URL,
            INFERENCE_VISION_MODEL,
            INFERENCE_VISION_PROFILES,
            INFERENCE_TRANSCRIBE_MODEL,
            INFERENCE_TRANSCRIBE_PROFILES,
        )
        if (environment.get(name) or "").strip()
    ]
    if not configured:
        return None
    vision_profiles = _model_profiles(environment, INFERENCE_VISION_PROFILES)
    transcribe_profiles = _model_profiles(environment, INFERENCE_TRANSCRIBE_PROFILES)
    vision_model = _default_model(environment, vision_profiles, INFERENCE_VISION_MODEL)
    if not (environment.get(INFERENCE_BASE_URL) or "").strip():
        raise ConfigurationError(f"{INFERENCE_BASE_URL} must be configured alongside {', '.join(configured)}")
    if vision_model is None:
        raise ConfigurationError(
            f"{INFERENCE_VISION_MODEL} or {INFERENCE_VISION_PROFILES} must be configured alongside "
            f"{', '.join(configured)}"
        )
    if transcribe_profiles and (environment.get(INFERENCE_TRANSCRIBE_PROFILE) or "").strip():
        raise ConfigurationError(
            f"{INFERENCE_TRANSCRIBE_PROFILE} names the single speech model; with {INFERENCE_TRANSCRIBE_PROFILES} "
            "each model is named in the list, so leave it empty"
        )
    return InferenceEndpoint(
        base_url=_inference_base_url(environment),
        api_key=environment.get(INFERENCE_API_KEY) or None,
        vision_model=vision_model,
        transcribe_model=_default_model(environment, transcribe_profiles, INFERENCE_TRANSCRIBE_MODEL),
        transcribe_profile=_transcribe_profile(environment),
        timeout_seconds=_positive_number(environment, INFERENCE_TIMEOUT_SECONDS),
        vision_profiles=vision_profiles,
        transcribe_profiles=transcribe_profiles,
    )


def _transport(environment: Mapping[str, str]) -> Transport:
    selected = (environment.get(TRANSPORT) or "stdio").strip().lower()
    if selected not in TRANSPORTS:
        raise ConfigurationError(f"{TRANSPORT} must be one of {', '.join(TRANSPORTS)}")
    return selected  # type: ignore[return-value]


def _tcp_port(environment: Mapping[str, str], name: str, *, default: int) -> int:
    raw = (environment.get(name) or "").strip()
    if not raw:
        return default
    try:
        port = int(raw)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a TCP port number") from error
    if not 1 <= port <= 65535:
        raise ConfigurationError(f"{name} must be a TCP port number")
    return port


def _name_list(environment: Mapping[str, str], name: str) -> tuple[str, ...]:
    """Split a comma-separated list, rejecting an entry that is only whitespace.

    An empty entry would reach the SDK as a name no client can send, so it is an operator error
    worth reporting rather than a value to drop quietly.
    """
    raw = (environment.get(name) or "").strip()
    if not raw:
        return ()
    entries = tuple(entry.strip() for entry in raw.split(","))
    if not all(entries):
        raise ConfigurationError(f"{name} must not contain an empty entry")
    return entries


def _http_transport(environment: Mapping[str, str]) -> HttpTransport:
    port = _tcp_port(environment, HTTP_PORT, default=DEFAULT_HTTP_PORT)
    # The names a caller dials by default: the two loopback ones, and this machine's own name, which
    # under Compose or Kubernetes is the service name a sibling workload uses. That third entry is
    # what lets a containerised deployment configure no list at all — leaving it out is what made
    # every such deployment enumerate the list by hand and then be answered 421 for getting it wrong.
    # It is not a hole in the rebinding defense: that defense stops a browser resolving an attacker's
    # domain to a local address, and this host's own name is not attacker-controlled. A deployment
    # reached by any *other* name must still say so.
    allowed_hosts = _name_list(environment, HTTP_ALLOWED_HOSTS) or tuple(
        dict.fromkeys((f"127.0.0.1:{port}", f"localhost:{port}", f"{socket.gethostname()}:{port}"))
    )
    return HttpTransport(
        host=(environment.get(HTTP_HOST) or "").strip() or DEFAULT_HTTP_HOST,
        port=port,
        allowed_hosts=allowed_hosts,
        # Empty by default, which refuses every browser origin and leaves a server-side client — the
        # only kind that reaches this server today — untouched, because it sends no Origin at all.
        allowed_origins=_name_list(environment, HTTP_ALLOWED_ORIGINS),
    )
