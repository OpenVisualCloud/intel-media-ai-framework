# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`make describe-model`: an operator's own model in, an operator profile document out.

What these prove is that the document the command writes is one the server installs, under the
identifier its content digests to, and that the command refuses the documents that would install and
then fail silently: an Ultralytics network with no sidecar, and a detector that names nothing it detects.

The describe container is faked on the module that calls it, because the claim here is what the host
does with a description, and the container's own output is covered where `describe_network` is.
"""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest

from acquisition import operator_profiles
from acquisition.descriptions import ModelDescription, ModelPortDescription
from acquisition.operator_profiles import OperatorModel, describe_model
from media_mcp.pipelines.models import InstalledProfiles, ModelProfileError
from scripts.describe_model import main

NETWORK = b"<net><!-- an operator's network --></net>"
WEIGHTS = b"operator weights"
SIDECAR = b"task: detect\n"


def _description(*, labels: str = "cat dog", model_type: str | None = None) -> ModelDescription:
    model_info = {"labels": labels} if labels else {}
    if model_type is not None:
        model_info["model_type"] = model_type
    port = ModelPortDescription(name="images", partial_shape="[1,3,640,640]", element_type="f32")
    return ModelDescription(model_info=model_info, inputs=[port], outputs=[port])


def _cache(tmp_path: Path, *, sidecar: bool = False) -> Path:
    cache_root = tmp_path / "cache"
    directory = cache_root / "mine" / "detector"
    directory.mkdir(parents=True)
    (directory / "model.xml").write_bytes(NETWORK)
    (directory / "model.bin").write_bytes(WEIGHTS)
    if sidecar:
        (directory / "metadata.yaml").write_bytes(SIDECAR)
    return cache_root


def _fake_describe(monkeypatch: pytest.MonkeyPatch, described: ModelDescription) -> list[Path]:
    seen: list[Path] = []

    def describe(network: Path) -> ModelDescription:
        seen.append(network)
        return described

    monkeypatch.setattr(operator_profiles, "describe_network", describe)
    return seen


def _expected_id(name: str, document: dict[str, object]) -> str:
    content = {key: value for key, value in document.items() if key != "profile_id"}
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return f"operator.{name}-{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]}"


def _describe(tmp_path: Path, cache_root: Path, **decisions: Any) -> Path:
    return describe_model(
        OperatorModel(name="mine", role="object_detection", **decisions),
        cache_root=cache_root,
        directory="mine/detector",
        output_root=tmp_path / "operator",
    )


@pytest.mark.anyio
async def test_describe_model_writes_a_document_the_server_installs_under_its_derived_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_root = _cache(tmp_path)
    seen = _fake_describe(monkeypatch, _description())

    written = _describe(tmp_path, cache_root)

    document = json.loads(written.read_text(encoding="utf-8"))
    profile_id = _expected_id("mine", document)
    assert written == tmp_path / "operator" / f"{profile_id}.json"
    assert document["profile_id"] == profile_id
    assert seen == [(cache_root / "mine" / "detector" / "model.xml").resolve()]
    assert document["pin"] == "operator_supplied"
    assert document["files"] == [
        {
            "role": "network",
            "path": "mine/detector/model.xml",
            "size_bytes": len(NETWORK),
            "sha256": hashlib.sha256(NETWORK).hexdigest(),
        },
        {
            "role": "weights",
            "path": "mine/detector/model.bin",
            "size_bytes": len(WEIGHTS),
            "sha256": hashlib.sha256(WEIGHTS).hexdigest(),
        },
    ]
    assert document["fingerprint"]["labels"] == ["cat", "dog"]
    assert document["inference"]["threshold"] == 0.5
    assert document["input"] == {
        "kind": "static",
        "width": 640,
        "height": 640,
        "layout": "NCHW",
        "color_order": "BGR",
    }
    assert document["source"]["license"] == "not stated by the operator"
    printed = capsys.readouterr().out
    assert profile_id in printed
    assert "MEDIA_MCP_OPERATOR_PROFILE_ROOT" in printed

    installed = InstalledProfiles.discover(cache_root, tmp_path / "operator")
    resolver = installed.resolvers_for_role("object_detection")[(profile_id, 1)]
    resolved = await resolver.resolve(profile_id, profile_version=1)
    assert resolved.weights_sha256 == hashlib.sha256(WEIGHTS).hexdigest()


def test_describe_model_records_the_metadata_sidecar_beside_the_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = _cache(tmp_path, sidecar=True)
    _fake_describe(monkeypatch, _description(model_type="YOLO"))

    document = json.loads(_describe(tmp_path, cache_root).read_text(encoding="utf-8"))

    assert document["files"][-1] == {
        "role": "metadata",
        "path": "mine/detector/metadata.yaml",
        "size_bytes": len(SIDECAR),
        "sha256": hashlib.sha256(SIDECAR).hexdigest(),
    }


def test_describe_model_refuses_an_ultralytics_network_without_its_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without `metadata.yaml` the element prerolls nothing and every call reports no detections."""
    cache_root = _cache(tmp_path)
    _fake_describe(monkeypatch, _description(model_type="YOLO"))

    with pytest.raises(RuntimeError, match="metadata.yaml"):
        _describe(tmp_path, cache_root)
    assert not (tmp_path / "operator").exists() or list((tmp_path / "operator").iterdir()) == []


def test_describe_model_refuses_a_detector_with_neither_labels_nor_a_model_proc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = _cache(tmp_path)
    _fake_describe(monkeypatch, _description(labels=""))

    with pytest.raises(ModelProfileError, match="neither fingerprint labels nor a model-proc"):
        _describe(tmp_path, cache_root)
    assert not (tmp_path / "operator").exists() or list((tmp_path / "operator").iterdir()) == []


def test_describe_model_stores_a_model_proc_by_its_own_digest_at_the_published_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Published at 0644 whatever the umask, because the server reading it runs as another user."""
    cache_root = _cache(tmp_path)
    _fake_describe(monkeypatch, _description(labels=""))
    model_proc = tmp_path / "detector-model-proc.json"
    payload = b'{"json_schema_version": "2.2.0"}'
    model_proc.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    previous = os.umask(0o077)
    try:
        written = _describe(tmp_path, cache_root, model_proc=model_proc)
    finally:
        os.umask(previous)

    stored = tmp_path / "operator" / "model-proc" / f"{digest}.json"
    assert stored.read_bytes() == payload
    document = json.loads(written.read_text(encoding="utf-8"))
    assert document["model_proc"] == {"path": f"model-proc/{digest}.json", "sha256": digest}
    for path in (written, stored):
        assert stat.S_IMODE(path.stat().st_mode) == 0o644
    for directory in (tmp_path / "operator", stored.parent):
        assert stat.S_IMODE(directory.stat().st_mode) == 0o755


def test_describing_the_same_model_twice_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_root = _cache(tmp_path)
    _fake_describe(monkeypatch, _description())
    first = _describe(tmp_path, cache_root)
    before = (first.read_bytes(), first.stat().st_mtime_ns)
    capsys.readouterr()

    second = _describe(tmp_path, cache_root)

    assert second == first
    assert (second.read_bytes(), second.stat().st_mtime_ns) == before
    assert "unchanged" in capsys.readouterr().out


@pytest.mark.security
def test_describe_model_refuses_to_overwrite_a_different_document_at_the_same_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = _cache(tmp_path)
    _fake_describe(monkeypatch, _description())
    written = _describe(tmp_path, cache_root)
    written.write_text("{}\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="different"):
        _describe(tmp_path, cache_root)
    assert written.read_text(encoding="utf-8") == "{}\n"


@pytest.mark.security
@pytest.mark.parametrize("directory", ["../outside", "/absolute", "mine/missing"])
def test_describe_model_refuses_a_directory_outside_the_cache_or_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, directory: str
) -> None:
    cache_root = _cache(tmp_path)
    (tmp_path / "outside").mkdir()
    seen = _fake_describe(monkeypatch, _description())

    with pytest.raises(RuntimeError, match="cache"):
        describe_model(
            OperatorModel(name="mine", role="object_detection"),
            cache_root=cache_root,
            directory=directory,
            output_root=tmp_path / "operator",
        )
    assert seen == []


def test_describe_model_refuses_weights_that_do_not_share_the_networks_stem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = _cache(tmp_path)
    (cache_root / "mine" / "detector" / "model.bin").rename(cache_root / "mine" / "detector" / "other.bin")
    seen = _fake_describe(monkeypatch, _description())

    with pytest.raises(RuntimeError, match="stem"):
        _describe(tmp_path, cache_root)
    assert seen == []


def test_the_command_defaults_its_output_to_the_operator_profile_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = _cache(tmp_path)
    _fake_describe(monkeypatch, _description())
    operator_root = tmp_path / "configured"
    monkeypatch.setenv("MEDIA_MCP_OPERATOR_PROFILE_ROOT", str(operator_root))

    main(
        [
            "--cache-root",
            str(cache_root),
            "--directory",
            "mine/detector",
            "--name",
            "mine",
            "--role",
            "object_detection",
            "--threshold",
            "0.3",
        ]
    )

    (written,) = operator_root.glob("operator.mine-*.json")
    assert json.loads(written.read_text(encoding="utf-8"))["inference"]["threshold"] == 0.3


def test_the_command_refuses_to_guess_an_output_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEDIA_MCP_OPERATOR_PROFILE_ROOT", raising=False)
    seen = _fake_describe(monkeypatch, _description())

    with pytest.raises(SystemExit):
        main(
            [
                "--cache-root",
                str(_cache(tmp_path)),
                "--directory",
                "mine/detector",
                "--name",
                "mine",
                "--role",
                "object_detection",
            ]
        )
    assert seen == []


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), 5.0, -0.1])
def test_describe_model_refuses_a_threshold_outside_zero_to_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threshold: float
) -> None:
    cache_root = _cache(tmp_path)
    seen = _fake_describe(monkeypatch, _description())

    with pytest.raises(RuntimeError, match="threshold"):
        _describe(tmp_path, cache_root, threshold=threshold)
    assert seen == []
    assert not (tmp_path / "operator").exists()


@pytest.mark.parametrize("placement", ["the_cache_root", "inside_the_cache_root", "containing_it"])
def test_describe_model_refuses_an_output_root_the_server_would_refuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, placement: str
) -> None:
    """The same overlap rule the server's configuration applies, so the command cannot write a root
    the server then refuses to start with."""
    cache_root = _cache(tmp_path)
    seen = _fake_describe(monkeypatch, _description())
    output_root = {
        "the_cache_root": cache_root,
        "inside_the_cache_root": cache_root / "operator",
        "containing_it": tmp_path,
    }[placement]

    with pytest.raises(RuntimeError, match="--output-root"):
        describe_model(
            OperatorModel(name="mine", role="object_detection"),
            cache_root=cache_root,
            directory="mine/detector",
            output_root=output_root,
        )
    assert seen == []
    assert not (cache_root / "operator").exists()
