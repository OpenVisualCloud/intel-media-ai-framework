# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import socket
from pathlib import Path

import pytest

from media_mcp.configuration import ConfigurationError, ServerConfiguration
from media_mcp.idempotency.memory import DEFAULT_MAX_TERMINAL_RECORDS
from media_mcp.inference.endpoint import (
    DEFAULT_TRANSCRIBE_PROFILE,
    DEFAULT_VISION_PROFILE,
    HostedModel,
    InferenceEndpoint,
    ModelProfileUnsupported,
)
from media_mcp.inference.speed import DeadlinePolicy
from media_mcp.pipelines.models import profiles_directory


def _environment(workspace_root: Path, **overrides: str) -> dict[str, str]:
    environment = {"MEDIA_MCP_WORKSPACE_ROOT": str(workspace_root)}
    environment.update(overrides)
    return environment


def test_configuration_reads_the_workspace_root_and_defaults_the_rest(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    configuration = ServerConfiguration.from_environment(_environment(workspace_root))

    assert configuration.workspace_root == workspace_root.resolve()
    assert configuration.principal_id == "developer"
    assert configuration.tenant_id == "local"
    # Left unset so the source resolver's own ceiling applies rather than a second copy of it.
    assert configuration.max_source_bytes is None
    assert configuration.model_cache_root is None


def test_configuration_requires_a_workspace_root() -> None:
    with pytest.raises(ConfigurationError, match="MEDIA_MCP_WORKSPACE_ROOT"):
        ServerConfiguration.from_environment({})


def test_configuration_rejects_a_workspace_root_that_is_not_a_directory(
    tmp_path: Path,
) -> None:
    # A path the operator expected to exist but that does not must fail at startup rather than at
    # the first tool call, where it would surface as a source failure and look like a caller error.
    missing = tmp_path / "absent"
    with pytest.raises(ConfigurationError, match="not a directory"):
        ServerConfiguration.from_environment(_environment(missing))

    regular_file = tmp_path / "file"
    regular_file.write_text("", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="not a directory"):
        ServerConfiguration.from_environment(_environment(regular_file))


@pytest.mark.security
def test_configuration_overrides_identity_and_source_ceiling(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    configuration = ServerConfiguration.from_environment(
        _environment(
            workspace_root,
            MEDIA_MCP_PRINCIPAL_ID="operator",
            MEDIA_MCP_TENANT_ID="demo",
            MEDIA_MCP_MAX_SOURCE_BYTES="1048576",
        )
    )

    assert (configuration.principal_id, configuration.tenant_id) == ("operator", "demo")
    assert configuration.max_source_bytes == 1_048_576


@pytest.mark.security
@pytest.mark.parametrize("value", ["", "not-a-number", "0", "-1"])
def test_configuration_rejects_an_unusable_source_ceiling(tmp_path: Path, value: str) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    with pytest.raises(ConfigurationError, match="MEDIA_MCP_MAX_SOURCE_BYTES"):
        ServerConfiguration.from_environment(_environment(workspace_root, MEDIA_MCP_MAX_SOURCE_BYTES=value))


def test_configuration_defaults_one_media_operation_and_a_day_of_replay(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    configuration = ServerConfiguration.from_environment(_environment(workspace_root))

    assert configuration.media_capacity == 1
    assert configuration.idempotency_retention_seconds == 24 * 60 * 60
    assert configuration.idempotency_max_records == DEFAULT_MAX_TERMINAL_RECORDS


def test_configuration_reads_media_capacity_and_idempotency_retention(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    configuration = ServerConfiguration.from_environment(
        _environment(
            workspace_root,
            MEDIA_MCP_MEDIA_CAPACITY="4",
            MEDIA_MCP_IDEMPOTENCY_RETENTION_SECONDS="1800",
            MEDIA_MCP_IDEMPOTENCY_MAX_RECORDS="512",
        )
    )

    assert configuration.media_capacity == 4
    assert configuration.idempotency_retention_seconds == 1800
    assert configuration.idempotency_max_records == 512


@pytest.mark.parametrize(
    "name",
    [
        "MEDIA_MCP_MEDIA_CAPACITY",
        "MEDIA_MCP_IDEMPOTENCY_RETENTION_SECONDS",
        "MEDIA_MCP_IDEMPOTENCY_MAX_RECORDS",
    ],
)
@pytest.mark.parametrize("value", ["", "not-a-number", "0", "-1", "nan", "inf"])
def test_configuration_rejects_an_unusable_runtime_bound(tmp_path: Path, name: str, value: str) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    with pytest.raises(ConfigurationError, match=name):
        ServerConfiguration.from_environment(_environment(workspace_root, **{name: value}))


def test_configuration_refuses_a_fractional_media_capacity(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    with pytest.raises(ConfigurationError, match="MEDIA_MCP_MEDIA_CAPACITY"):
        ServerConfiguration.from_environment(_environment(workspace_root, MEDIA_MCP_MEDIA_CAPACITY="1.5"))


@pytest.mark.parametrize(
    "value",
    [
        # A role outside the closed set, and the near-miss spellings an operator types.
        "ball_detection:16",
        "pose:32",
        "POSE_ESTIMATION:32",
        "speech_recognition:8",
        # A count that is not a positive integer.
        "pose_estimation:0",
        "pose_estimation:-4",
        "pose_estimation:1.5",
        "pose_estimation:many",
        "pose_estimation:",
        # An entry that names no count, an empty entry, and one role named twice.
        "pose_estimation",
        "pose_estimation:32,,object_detection:16",
        "pose_estimation:32,pose_estimation:16",
    ],
)
def test_configuration_refuses_inference_threads_it_cannot_apply(tmp_path: Path, value: str) -> None:
    """Refused at startup, naming the variable, rather than as a pipeline that will not start.

    `gvadetect` refuses an engine key it does not know only when the instance is created, so a typo
    left to the element would surface on the first request as a startup failure that names no setting.
    """
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    with pytest.raises(ConfigurationError, match="MEDIA_MCP_INFERENCE_THREADS"):
        ServerConfiguration.from_environment(_environment(workspace_root, MEDIA_MCP_INFERENCE_THREADS=value))


def test_configuration_reads_inference_threads_per_role(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    configuration = ServerConfiguration.from_environment(
        _environment(
            workspace_root,
            MEDIA_MCP_INFERENCE_THREADS=("pose_estimation:32, person_reidentification:32,object_detection:16"),
        )
    )

    threads = configuration.inference_threads
    assert threads.for_role("pose_estimation") == 32
    assert threads.for_role("person_reidentification") == 32
    assert threads.for_role("object_detection") == 16
    # A role the setting does not name keeps the plugin's own default.
    assert threads.for_role("text_detection") is None
    assert threads.for_role("text_recognition") is None


@pytest.mark.parametrize("value", [None, "", "   "])
def test_configuration_leaves_every_role_at_the_plugin_default_by_default(tmp_path: Path, value: str | None) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    overrides = {} if value is None else {"MEDIA_MCP_INFERENCE_THREADS": value}

    configuration = ServerConfiguration.from_environment(_environment(workspace_root, **overrides))

    for role in (
        "object_detection",
        "text_detection",
        "text_recognition",
        "pose_estimation",
        "person_reidentification",
    ):
        assert configuration.inference_threads.for_role(role) is None


def test_the_tracking_feature_interval_defaults_to_every_third_frame(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    for overrides in ({}, {"MEDIA_MCP_TRACKING_FEATURE_INTERVAL": ""}):
        configuration = ServerConfiguration.from_environment(_environment(workspace_root, **overrides))
        assert configuration.tracking_feature_interval == 3


@pytest.mark.parametrize("value", ["1", "2", "3"])
def test_the_tracking_feature_interval_reads_each_measured_value(tmp_path: Path, value: str) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    configuration = ServerConfiguration.from_environment(
        _environment(workspace_root, MEDIA_MCP_TRACKING_FEATURE_INTERVAL=value)
    )

    assert configuration.tracking_feature_interval == int(value)


@pytest.mark.parametrize("value", ["0", "4", "-1", "2.5", "three", " 3x"])
def test_the_tracking_feature_interval_refuses_a_value_nobody_measured(tmp_path: Path, value: str) -> None:
    """1 to 3 is the range a measurement spike and the identity labels covered; past it is a guess."""
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    with pytest.raises(ConfigurationError, match="MEDIA_MCP_TRACKING_FEATURE_INTERVAL"):
        ServerConfiguration.from_environment(_environment(workspace_root, MEDIA_MCP_TRACKING_FEATURE_INTERVAL=value))


def test_the_model_cache_root_is_the_whole_local_model_configuration(tmp_path: Path) -> None:
    """One variable turns on every committed locally-modelled tool, and no second one has to agree.

    A committed profile document is package data rather than deployment configuration, so nothing here
    names a document, a path inside a container image, or a per-profile setting. Which profiles that
    cache actually installs is `media_mcp.composition`'s decision and is tested there. The operator
    profile root is the one optional addition, and leaving it unset changes nothing.
    """
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    cache_root = tmp_path / "cache"
    cache_root.mkdir()

    configuration = ServerConfiguration.from_environment(
        _environment(workspace_root, MEDIA_MCP_MODEL_CACHE_ROOT=str(cache_root))
    )

    assert configuration.model_cache_root == cache_root.resolve()
    assert configuration.operator_profile_root is None


def test_configuration_reads_an_operator_profile_root_beside_the_cache_root(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    operator_root = tmp_path / "operator-profiles"
    operator_root.mkdir()

    configuration = ServerConfiguration.from_environment(
        _environment(
            workspace_root,
            MEDIA_MCP_MODEL_CACHE_ROOT=str(cache_root),
            MEDIA_MCP_OPERATOR_PROFILE_ROOT=str(operator_root),
        )
    )

    assert configuration.operator_profile_root == operator_root.resolve()


def test_an_operator_profile_root_without_a_model_cache_root_is_refused(tmp_path: Path) -> None:
    """An operator document records cache-relative files, so it describes nothing without a cache."""
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    operator_root = tmp_path / "operator-profiles"
    operator_root.mkdir()

    with pytest.raises(ConfigurationError, match="MEDIA_MCP_OPERATOR_PROFILE_ROOT.*MEDIA_MCP_MODEL_CACHE_ROOT"):
        ServerConfiguration.from_environment(
            _environment(workspace_root, MEDIA_MCP_OPERATOR_PROFILE_ROOT=str(operator_root))
        )


def test_an_operator_profile_root_the_server_cannot_list_is_refused(tmp_path: Path) -> None:
    """Unlistable must not read as empty: a root holding a broken document would install nothing."""
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    operator_root = tmp_path / "operator-profiles"
    operator_root.mkdir()
    (operator_root / "operator.broken-0000000000000000.json").write_text("{}", encoding="utf-8")
    operator_root.chmod(0o311)
    try:
        with pytest.raises(ConfigurationError, match="MEDIA_MCP_OPERATOR_PROFILE_ROOT"):
            ServerConfiguration.from_environment(
                _environment(
                    workspace_root,
                    MEDIA_MCP_MODEL_CACHE_ROOT=str(cache_root),
                    MEDIA_MCP_OPERATOR_PROFILE_ROOT=str(operator_root),
                )
            )
    finally:
        operator_root.chmod(0o755)


@pytest.mark.parametrize(
    "placement",
    [
        "the_cache_root",
        "inside_the_cache_root",
        "containing_the_cache_root",
        "the_workspace_root",
        "inside_the_workspace_root",
        "the_profiles_package",
        "inside_the_profiles_package",
        "containing_the_profiles_package",
    ],
)
def test_an_operator_profile_root_overlapping_another_root_is_refused(tmp_path: Path, placement: str) -> None:
    """Overlap would let one tree's files pass for another's: bytes as documents, documents as package data."""

    outer = tmp_path / "outer"
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    cache_root = outer / "cache"
    cache_root.mkdir(parents=True)
    package = profiles_directory().resolve()
    operator_root = {
        "the_cache_root": cache_root,
        "inside_the_cache_root": cache_root / "operator",
        "containing_the_cache_root": outer,
        "the_workspace_root": workspace_root,
        "inside_the_workspace_root": workspace_root / "operator",
        "the_profiles_package": package,
        "inside_the_profiles_package": package / "model-proc",
        "containing_the_profiles_package": package.parent,
    }[placement]
    operator_root.mkdir(exist_ok=True)

    with pytest.raises(ConfigurationError, match="MEDIA_MCP_OPERATOR_PROFILE_ROOT"):
        ServerConfiguration.from_environment(
            _environment(
                workspace_root,
                MEDIA_MCP_MODEL_CACHE_ROOT=str(cache_root),
                MEDIA_MCP_OPERATOR_PROFILE_ROOT=str(operator_root),
            )
        )


def test_configuration_rejects_a_model_cache_root_that_is_not_a_directory(
    tmp_path: Path,
) -> None:
    # Unset is a deployment with fewer tools, which the default case above covers. A path the operator
    # meant to exist and that does not is an error worth reporting at startup, because the tools it
    # would have installed are decided from what it holds.
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    regular_file = tmp_path / "cache.json"
    regular_file.write_text("{}", encoding="utf-8")

    for value in (tmp_path / "absent", regular_file):
        with pytest.raises(ConfigurationError, match="MEDIA_MCP_MODEL_CACHE_ROOT"):
            ServerConfiguration.from_environment(_environment(workspace_root, MEDIA_MCP_MODEL_CACHE_ROOT=str(value)))


def test_configuration_reads_the_inference_endpoint(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    configuration = ServerConfiguration.from_environment(
        _environment(
            workspace_root,
            MEDIA_MCP_INFERENCE_BASE_URL="https://gateway.invalid/v1",
            MEDIA_MCP_INFERENCE_API_KEY="secret",
            MEDIA_MCP_INFERENCE_VISION_MODEL="a-vision-model",
            MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL="a-speech-model",
            MEDIA_MCP_INFERENCE_TIMEOUT_SECONDS="30",
        )
    )

    endpoint = configuration.inference_endpoint
    assert endpoint is not None
    assert endpoint.base_url == "https://gateway.invalid/v1"
    assert endpoint.api_key == "secret"
    assert endpoint.vision_model == "a-vision-model"
    assert endpoint.transcribe_model == "a-speech-model"
    assert endpoint.timeout_seconds == 30.0


def test_configuration_leaves_the_inference_endpoint_unset_by_default(tmp_path: Path) -> None:
    # A server with no endpoint configured is a valid server with fewer tools, exactly as the model
    # profile already works. The deterministic tool-listing tests depend on that staying true.
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    configuration = ServerConfiguration.from_environment(_environment(workspace_root))

    assert configuration.inference_endpoint is None


def test_configuration_requires_a_vision_model_alongside_the_base_url(tmp_path: Path) -> None:
    # A base URL with no model name would defer the failure to the first tool call, where it reads
    # like a model outage rather than the operator error it is.
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    with pytest.raises(ConfigurationError, match="MEDIA_MCP_INFERENCE_VISION_MODEL"):
        ServerConfiguration.from_environment(
            _environment(
                workspace_root,
                MEDIA_MCP_INFERENCE_BASE_URL="https://gateway.invalid/v1",
            )
        )


def test_configuration_requires_a_base_url_alongside_a_model_name(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    with pytest.raises(ConfigurationError, match="MEDIA_MCP_INFERENCE_BASE_URL"):
        ServerConfiguration.from_environment(
            _environment(
                workspace_root,
                MEDIA_MCP_INFERENCE_VISION_MODEL="a-vision-model",
            )
        )


@pytest.mark.parametrize("base_url", ["", "gateway.invalid/v1", "ftp://gateway.invalid"])
def test_configuration_rejects_a_base_url_that_is_not_http(tmp_path: Path, base_url: str) -> None:
    # A credential is sent to this URL, so the scheme is a security property rather than a format
    # preference: an unencrypted or non-HTTP scheme must fail before the first request carries a key.
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    with pytest.raises(ConfigurationError, match="MEDIA_MCP_INFERENCE_BASE_URL"):
        ServerConfiguration.from_environment(
            _environment(
                workspace_root,
                MEDIA_MCP_INFERENCE_BASE_URL=base_url,
                MEDIA_MCP_INFERENCE_VISION_MODEL="a-vision-model",
            )
        )


def test_configuration_reads_the_transcription_capability_alias(tmp_path: Path) -> None:
    """The operator's alias must actually reach the endpoint, and be trimmed on the way.

    Nothing read this variable before, so a misspelled constant would have left every deployment
    publishing the default while ignoring the alias, with the whole suite green. Surrounding
    whitespace is stripped because the value is published in every transcript's lineage as
    `execution.model_profile`, and a trailing space there is a different key to whoever stores it.
    """
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    configuration = ServerConfiguration.from_environment(
        _environment(
            workspace_root,
            MEDIA_MCP_INFERENCE_BASE_URL="https://gateway.invalid/v1",
            MEDIA_MCP_INFERENCE_VISION_MODEL="a-vision-model",
            MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL="a-speech-model",
            MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILE="  fast-speech-to-text  ",
        )
    )

    assert configuration.inference_endpoint is not None
    assert configuration.inference_endpoint.transcribe_profile == "fast-speech-to-text"


@pytest.mark.parametrize("value", [None, "", "   "])
def test_configuration_defaults_the_transcription_alias_when_it_says_nothing(tmp_path: Path, value: str | None) -> None:
    """An unset alias is a deployment that has not renamed the capability, not a broken one.

    A blank value reads as unset for the same reason an empty one does — a shell exports both the
    same way — so it falls back to the endpoint's own default rather than reaching a consumer as a
    profile made of spaces.
    """
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    alias = {} if value is None else {"MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILE": value}

    configuration = ServerConfiguration.from_environment(
        _environment(
            workspace_root,
            MEDIA_MCP_INFERENCE_BASE_URL="https://gateway.invalid/v1",
            MEDIA_MCP_INFERENCE_VISION_MODEL="a-vision-model",
            MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL="a-speech-model",
            **alias,
        )
    )

    assert configuration.inference_endpoint is not None
    assert configuration.inference_endpoint.transcribe_profile == DEFAULT_TRANSCRIBE_PROFILE


@pytest.mark.parametrize(
    "value",
    ["https://gateway.invalid/v1", "http://gateway.invalid", "ftp://gateway.invalid"],
)
def test_configuration_refuses_a_transcription_alias_that_is_a_url(tmp_path: Path, value: str) -> None:
    """The published description promises a capability name, never a URL or raw model identifier.

    This value becomes `execution.model_profile` in every transcript result, so an endpoint URL
    pasted here would publish the gateway's address to every consumer of a stored transcript.
    """
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    with pytest.raises(ConfigurationError, match="MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILE"):
        ServerConfiguration.from_environment(
            _environment(
                workspace_root,
                MEDIA_MCP_INFERENCE_BASE_URL="https://gateway.invalid/v1",
                MEDIA_MCP_INFERENCE_VISION_MODEL="a-vision-model",
                MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL="a-speech-model",
                MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILE=value,
            )
        )


# A non-finite timeout is refused because the setting exists to bound one request: infinity removes
# the bound, and NaN reaches the HTTP client as a value no comparison can order.
@pytest.mark.parametrize("value", ["", "not-a-number", "0", "-1", "nan", "inf"])
def test_configuration_rejects_an_unusable_inference_timeout(tmp_path: Path, value: str) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    with pytest.raises(ConfigurationError, match="MEDIA_MCP_INFERENCE_TIMEOUT_SECONDS"):
        ServerConfiguration.from_environment(
            _environment(
                workspace_root,
                MEDIA_MCP_INFERENCE_BASE_URL="https://gateway.invalid/v1",
                MEDIA_MCP_INFERENCE_VISION_MODEL="a-vision-model",
                MEDIA_MCP_INFERENCE_TIMEOUT_SECONDS=value,
            )
        )


@pytest.mark.security
def test_configuration_serves_stdio_on_loopback_by_default(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    configuration = ServerConfiguration.from_environment(_environment(workspace_root))

    assert configuration.transport == "stdio"
    assert configuration.http.host == "127.0.0.1"
    assert configuration.http.port == 8765
    assert configuration.http.path == "/mcp"
    # Both loopback names a caller dials, because the SDK matches the Host header exactly and
    # answers 421 to a name outside the list — `localhost:8765` and `127.0.0.1:8765` are different
    # names for one address, and a client picks either.
    assert configuration.http.allowed_hosts == (
        "127.0.0.1:8765",
        "localhost:8765",
        f"{socket.gethostname()}:8765",
    )
    # No browser origin is allowed until an operator names one. A server-side client sends no Origin
    # at all, so this refuses a browser without refusing the clients that exist today.
    assert not configuration.http.allowed_origins


def test_configuration_selects_the_http_transport_and_its_endpoint(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    configuration = ServerConfiguration.from_environment(
        _environment(
            workspace_root,
            MEDIA_MCP_TRANSPORT="http",
            MEDIA_MCP_HTTP_HOST="0.0.0.0",
            MEDIA_MCP_HTTP_PORT="9000",
            MEDIA_MCP_HTTP_ALLOWED_HOSTS="media-mcp:9000, localhost:9000",
            MEDIA_MCP_HTTP_ALLOWED_ORIGINS="http://langflow.internal",
        )
    )

    assert configuration.transport == "http"
    assert configuration.http.host == "0.0.0.0"
    assert configuration.http.port == 9000
    assert configuration.http.allowed_hosts == ("media-mcp:9000", "localhost:9000")
    assert configuration.http.allowed_origins == ("http://langflow.internal",)


@pytest.mark.security
def test_configuration_defaults_the_allowed_hosts_to_the_configured_port(tmp_path: Path) -> None:
    # The default follows the port rather than restating 8765, or a server on another port would
    # answer 421 to every caller that reached it. It carries this machine's own name at that port as
    # well, so a container reached by its service name needs no list of its own.
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    configuration = ServerConfiguration.from_environment(_environment(workspace_root, MEDIA_MCP_HTTP_PORT="9100"))

    assert configuration.http.allowed_hosts == (
        "127.0.0.1:9100",
        "localhost:9100",
        f"{socket.gethostname()}:9100",
    )


@pytest.mark.parametrize("value", ["sse", "HTTPS", "streamable", " "])
def test_configuration_rejects_an_unknown_transport(tmp_path: Path, value: str) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    with pytest.raises(ConfigurationError, match="MEDIA_MCP_TRANSPORT"):
        ServerConfiguration.from_environment(_environment(workspace_root, MEDIA_MCP_TRANSPORT=value))


@pytest.mark.parametrize("value", ["not-a-number", "0", "65536", "-1", "80.5"])
def test_configuration_rejects_an_unusable_http_port(tmp_path: Path, value: str) -> None:
    # Resolved whichever transport is selected, so a malformed port fails at startup rather than the
    # next time somebody switches transport.
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    with pytest.raises(ConfigurationError, match="MEDIA_MCP_HTTP_PORT"):
        ServerConfiguration.from_environment(_environment(workspace_root, MEDIA_MCP_HTTP_PORT=value))


@pytest.mark.security
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("MEDIA_MCP_HTTP_ALLOWED_HOSTS", "localhost:8765,"),
        ("MEDIA_MCP_HTTP_ALLOWED_HOSTS", "localhost:8765, ,127.0.0.1:8765"),
        ("MEDIA_MCP_HTTP_ALLOWED_ORIGINS", ",http://langflow.internal"),
    ],
)
def test_configuration_rejects_an_empty_entry_in_an_allowed_list(tmp_path: Path, name: str, value: str) -> None:
    # An empty entry reaches the SDK as a name no client can send, so it is an operator error worth
    # reporting rather than a value to drop quietly.
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    with pytest.raises(ConfigurationError, match=name):
        ServerConfiguration.from_environment(_environment(workspace_root, **{name: value}))


def test_the_workspace_root_must_be_writable_at_startup(tmp_path) -> None:
    """An unwritable workspace is an operator error, and it used to surface three calls later.

    Every artifact-producing tool writes beneath this root, so a root the server cannot write is a
    deployment that cannot do its job — but existence was all that was checked, so the first symptom
    was `ARTIFACT_WRITE_FAILED` on a tool call, which reads like the caller's fault. Under rootless
    Docker with the image's own uid that is exactly what happened, and the cause was a `--user` flag.
    """
    workspace = tmp_path / "workspace"
    (workspace / "inputs").mkdir(parents=True)
    workspace.chmod(0o500)
    try:
        with pytest.raises(ConfigurationError) as refused:
            ServerConfiguration.from_environment({"MEDIA_MCP_WORKSPACE_ROOT": str(workspace)})
    finally:
        workspace.chmod(0o700)

    assert "MEDIA_MCP_WORKSPACE_ROOT" in str(refused.value)
    assert "writable" in str(refused.value)


@pytest.mark.security
def test_the_default_allowed_hosts_cover_this_machine_s_own_name(tmp_path) -> None:
    """So a container reached by its service name needs no allowed-host configuration at all.

    Under Compose and Kubernetes alike the hostname *is* the name callers dial, and leaving it out was
    the whole reason a deployment had to enumerate the list by hand — then be answered `421` when it
    got that list wrong. Adding it is not a hole in the rebinding defense: that defense exists to stop
    a browser resolving an attacker's domain to a local address, and this machine's own name is not
    attacker-controlled.
    """

    workspace = tmp_path / "workspace"
    (workspace / "inputs").mkdir(parents=True)

    configuration = ServerConfiguration.from_environment(
        {
            "MEDIA_MCP_WORKSPACE_ROOT": str(workspace),
            "MEDIA_MCP_TRANSPORT": "http",
            "MEDIA_MCP_HTTP_PORT": "9123",
        }
    )

    assert configuration.http.allowed_hosts == (
        "127.0.0.1:9123",
        "localhost:9123",
        f"{socket.gethostname()}:9123",
    )


@pytest.mark.security
def test_an_explicit_allowed_host_list_still_wins_over_the_default(tmp_path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "inputs").mkdir(parents=True)

    configuration = ServerConfiguration.from_environment(
        {
            "MEDIA_MCP_WORKSPACE_ROOT": str(workspace),
            "MEDIA_MCP_TRANSPORT": "http",
            "MEDIA_MCP_HTTP_ALLOWED_HOSTS": "only.example:8765",
        }
    )

    assert configuration.http.allowed_hosts == ("only.example:8765",)


def _endpoint_from(tmp_path: Path, **settings: str):
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    return ServerConfiguration.from_environment(
        _environment(workspace_root, MEDIA_MCP_INFERENCE_BASE_URL="https://gateway.invalid/v1", **settings)
    ).inference_endpoint


def test_configuration_reads_the_models_a_caller_may_choose_in_order(tmp_path: Path) -> None:
    endpoint = _endpoint_from(
        tmp_path,
        MEDIA_MCP_INFERENCE_VISION_PROFILES="florence2-base=microsoft/Florence-2-base, qwen3-vl=Qwen/Qwen3-VL",
        MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILES=(
            "whisper-large-v3=openai/whisper-large-v3,whisper-small=openai/whisper-small"
        ),
    )

    assert endpoint is not None
    assert endpoint.vision_choices == (
        HostedModel("florence2-base", "microsoft/Florence-2-base"),
        HostedModel("qwen3-vl", "Qwen/Qwen3-VL"),
    )
    assert [choice.name for choice in endpoint.transcribe_choices] == ["whisper-large-v3", "whisper-small"]
    # The first listed model is each capability's default, which every older reader still finds here.
    assert endpoint.vision_model == "microsoft/Florence-2-base"
    assert endpoint.transcribe_model == "openai/whisper-large-v3"
    assert endpoint.configured_models == (
        "microsoft/Florence-2-base",
        "Qwen/Qwen3-VL",
        "openai/whisper-large-v3",
        "openai/whisper-small",
    )


def test_configuration_offers_a_single_model_under_its_existing_name(tmp_path: Path) -> None:
    """A deployment that lists no models keeps the names its results always carried."""
    endpoint = _endpoint_from(
        tmp_path,
        MEDIA_MCP_INFERENCE_VISION_MODEL="a-vision-model",
        MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL="a-speech-model",
    )

    assert endpoint is not None
    assert endpoint.vision_choices == (HostedModel(DEFAULT_VISION_PROFILE, "a-vision-model"),)
    assert endpoint.transcribe_choices == (HostedModel(DEFAULT_TRANSCRIBE_PROFILE, "a-speech-model"),)


def test_configuration_accepts_a_single_model_setting_that_repeats_the_first_listed_one(tmp_path: Path) -> None:
    endpoint = _endpoint_from(
        tmp_path,
        MEDIA_MCP_INFERENCE_VISION_MODEL="model-a",
        MEDIA_MCP_INFERENCE_VISION_PROFILES="first=model-a,second=model-b",
    )

    assert endpoint is not None
    assert endpoint.vision_model == "model-a"


def test_configuration_refuses_a_single_model_setting_that_disagrees_with_the_list(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="MEDIA_MCP_INFERENCE_VISION_MODEL must be empty or the first model"):
        _endpoint_from(
            tmp_path,
            MEDIA_MCP_INFERENCE_VISION_MODEL="model-b",
            MEDIA_MCP_INFERENCE_VISION_PROFILES="first=model-a,second=model-b",
        )


def test_configuration_refuses_a_speech_alias_beside_a_speech_list(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILE names the single"):
        _endpoint_from(
            tmp_path,
            MEDIA_MCP_INFERENCE_VISION_MODEL="a-vision-model",
            MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILES="whisper=openai/whisper-small",
            MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILE="speech",
        )


@pytest.mark.security
@pytest.mark.parametrize(
    ("entries", "reason"),
    [
        ("microsoft/Florence-2-base", "entries must be name=model"),
        ("=microsoft/Florence-2-base", "entries must be name=model"),
        ("florence=", "entries must be name=model"),
        ("Florence=microsoft/Florence-2-base", "names must be lowercase"),
        ("a name=model", "names must be lowercase"),
        ("vision=https://elsewhere.invalid/model", "never a URL"),
        ("vision=model-a,vision=model-b", "names 'vision' twice"),
    ],
)
def test_configuration_refuses_a_model_list_it_cannot_publish(tmp_path: Path, entries: str, reason: str) -> None:
    """Every name is the operator's and appears in results, so one that is missing or malformed stops startup."""
    with pytest.raises(ConfigurationError, match=reason):
        _endpoint_from(tmp_path, MEDIA_MCP_INFERENCE_VISION_PROFILES=entries)


def test_configuration_still_requires_a_vision_model_when_only_speech_is_listed(tmp_path: Path) -> None:
    with pytest.raises(
        ConfigurationError, match="MEDIA_MCP_INFERENCE_VISION_MODEL or MEDIA_MCP_INFERENCE_VISION_PROFILES"
    ):
        _endpoint_from(tmp_path, MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILES="whisper=openai/whisper-small")


@pytest.mark.security
def test_an_endpoint_resolves_a_chosen_name_and_refuses_one_it_does_not_offer() -> None:
    endpoint = InferenceEndpoint(
        base_url="https://gateway.invalid/v1",
        api_key=None,
        vision_model="model-a",
        transcribe_model=None,
        vision_profiles=(HostedModel("first", "model-a"), HostedModel("second", "model-b")),
    )

    assert endpoint.vision_for(None) == HostedModel("first", "model-a")
    assert endpoint.vision_for("second") == HostedModel("second", "model-b")
    with pytest.raises(ModelProfileUnsupported, match="choose one of: first, second"):
        endpoint.vision_for("third")
    with pytest.raises(ModelProfileUnsupported, match="serves no speech model"):
        endpoint.transcribe_for(None)


def test_an_endpoint_refuses_a_default_model_that_is_not_the_first_listed_one() -> None:
    with pytest.raises(ValueError, match="first listed profile's model"):
        InferenceEndpoint(
            base_url="https://gateway.invalid/v1",
            api_key=None,
            vision_model="model-b",
            transcribe_model=None,
            vision_profiles=(HostedModel("first", "model-a"),),
        )


def _configuration(tmp_path: Path, **settings: str) -> ServerConfiguration:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir(exist_ok=True)
    return ServerConfiguration.from_environment(_environment(workspace_root, **settings))


def test_configuration_defaults_the_deadline_rule_and_keeps_measurements_in_the_workspace(tmp_path: Path) -> None:
    configuration = _configuration(tmp_path)

    assert configuration.deadline_policy == DeadlinePolicy()
    assert configuration.speed_file == configuration.workspace_root / ".media-mcp" / "inference-speed.json"


def test_configuration_reads_each_part_of_the_deadline_rule(tmp_path: Path) -> None:
    configuration = _configuration(
        tmp_path,
        MEDIA_MCP_DEADLINE_FACTOR="2",
        MEDIA_MCP_DEADLINE_SLACK_SECONDS="0",
        MEDIA_MCP_DEADLINE_FLOOR_SECONDS="5",
        MEDIA_MCP_DEADLINE_CEILING_SECONDS="900",
    )

    assert configuration.deadline_policy == DeadlinePolicy(
        factor=2, slack_seconds=0, floor_seconds=5, ceiling_seconds=900
    )


@pytest.mark.security
@pytest.mark.parametrize(
    ("settings", "reason"),
    [
        ({"MEDIA_MCP_DEADLINE_FACTOR": "fast"}, "must be a number"),
        ({"MEDIA_MCP_DEADLINE_SLACK_SECONDS": "-1"}, "not negative"),
        ({"MEDIA_MCP_DEADLINE_CEILING_SECONDS": "7200"}, "at most 3600"),
        ({"MEDIA_MCP_DEADLINE_FACTOR": "0.5"}, "contradict each other"),
        ({"MEDIA_MCP_DEADLINE_FLOOR_SECONDS": "600", "MEDIA_MCP_DEADLINE_CEILING_SECONDS": "300"}, "contradict"),
    ],
)
def test_configuration_refuses_a_deadline_rule_it_cannot_apply(
    tmp_path: Path, settings: dict[str, str], reason: str
) -> None:
    with pytest.raises(ConfigurationError, match=reason):
        _configuration(tmp_path, **settings)


def test_configuration_sets_caption_concurrency_per_vision_model(tmp_path: Path) -> None:
    configuration = _configuration(
        tmp_path,
        MEDIA_MCP_INFERENCE_BASE_URL="https://gateway.invalid/v1",
        MEDIA_MCP_INFERENCE_VISION_PROFILES="small=model-a,large=model-b",
        MEDIA_MCP_CAPTION_CONCURRENCY="32,large=2",
    )

    assert configuration.caption_concurrency == 32
    assert configuration.caption_profile_concurrency == {"large": 2}


def test_configuration_reads_caption_concurrency_with_spaces_around_the_separators(tmp_path: Path) -> None:
    configuration = _configuration(
        tmp_path,
        MEDIA_MCP_INFERENCE_BASE_URL="https://gateway.invalid/v1",
        MEDIA_MCP_INFERENCE_VISION_PROFILES="small=model-a,large=model-b",
        MEDIA_MCP_CAPTION_CONCURRENCY=" 32 , large = 2 ",
    )

    assert configuration.caption_concurrency == 32
    assert configuration.caption_profile_concurrency == {"large": 2}


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("0", "counts at least 1"),
        ("many", "a count or name=count"),
        ("32,unknown=2", "not a configured vision model"),
        ("\u00b2", "a count or name=count"),
        ("32,,", "a count or name=count"),
        ("=2", "a count or name=count"),
        ("32,4", "more than one count for every model"),
        ("image-captioning=2,image-captioning=4", "twice"),
    ],
)
def test_configuration_refuses_a_caption_concurrency_it_cannot_apply(tmp_path: Path, value: str, reason: str) -> None:
    with pytest.raises(ConfigurationError, match=reason):
        _configuration(
            tmp_path,
            MEDIA_MCP_INFERENCE_BASE_URL="https://gateway.invalid/v1",
            MEDIA_MCP_INFERENCE_VISION_MODEL="model-a",
            MEDIA_MCP_CAPTION_CONCURRENCY=value,
        )


def test_configuration_leaves_one_request_bounded_only_by_its_calls_deadline_by_default(tmp_path: Path) -> None:
    endpoint = _endpoint_from(tmp_path, MEDIA_MCP_INFERENCE_VISION_MODEL="a-vision-model")

    assert endpoint is not None
    assert endpoint.timeout_seconds is None


@pytest.mark.parametrize(("value", "expected"), [("", False), ("0", False), ("1", True), ("yes", True)])
def test_configuration_reads_the_warm_up_switch(tmp_path: Path, value: str, expected: bool) -> None:
    assert _configuration(tmp_path, MEDIA_MCP_INFERENCE_WARMUP=value).inference_warm_up is expected


def test_configuration_refuses_a_warm_up_switch_it_cannot_read(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="MEDIA_MCP_INFERENCE_WARMUP must be 1 or 0"):
        _configuration(tmp_path, MEDIA_MCP_INFERENCE_WARMUP="sometimes")


def test_configuration_refuses_a_speech_alias_a_caller_could_not_send_back(tmp_path: Path) -> None:
    """The single speech model is offered under its alias, so the alias must be a name a caller can send."""
    with pytest.raises(ConfigurationError, match="MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILE must be lowercase"):
        _endpoint_from(
            tmp_path,
            MEDIA_MCP_INFERENCE_VISION_MODEL="a-vision-model",
            MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL="a-speech-model",
            MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILE="Speech-Large",
        )
