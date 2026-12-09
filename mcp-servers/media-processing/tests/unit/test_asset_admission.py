# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import hashlib
import os
import stat
from pathlib import Path

import pytest

from media_mcp.assets.admission import (
    AdmittedAssetSpec,
    AssetAdmissionError,
    ExternalAssetImporter,
    ExternalAssetVerifier,
)


def _asset(
    content: bytes = b"verified asset",
    *,
    asset_id: str = "fixture",
    filename: str = "fixture.bin",
) -> AdmittedAssetSpec:
    return AdmittedAssetSpec(
        asset_id=asset_id,
        contained_path=f"profile/{filename}",
        size_bytes=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
    )


@pytest.mark.security
def test_external_asset_import_is_atomic_and_offline_verifiable(
    tmp_path: Path,
) -> None:
    content = b"verified asset"
    source = tmp_path / "source.bin"
    source.write_bytes(content)
    cache_root = tmp_path / "cache"

    imported = ExternalAssetImporter(assets=[_asset(content)], cache_root=cache_root).import_sources(
        {"fixture": source}
    )

    assert imported[0].path.read_bytes() == content
    assert not list(cache_root.rglob("*.part"))
    assert ExternalAssetVerifier(assets=[_asset(content)], cache_root=cache_root).verify() == imported


def test_external_asset_import_publishes_assets_a_container_user_can_read(
    tmp_path: Path,
) -> None:
    # The published cache is mounted read-only into the pinned image, whose process runs as an
    # unprivileged user that never owns these files. So publication mode cannot be left to the
    # operator's umask: under a restrictive one the bytes verify on the host and are then
    # unreadable in the container, which is what happened to an earlier basketball profile.
    content = b"verified asset"
    source = tmp_path / "source.bin"
    source.write_bytes(content)
    cache_root = tmp_path / "cache"
    restrictive_umask = os.umask(0o077)
    try:
        imported = ExternalAssetImporter(assets=[_asset(content)], cache_root=cache_root).import_sources(
            {"fixture": source}
        )
    finally:
        os.umask(restrictive_umask)

    assert stat.S_IMODE(imported[0].path.stat().st_mode) == 0o644
    assert stat.S_IMODE((cache_root / "profile").stat().st_mode) == 0o755


def test_external_asset_import_publishes_no_partial_profile_on_failure(
    tmp_path: Path,
) -> None:
    first = _asset(asset_id="first", filename="first.bin")
    second = _asset(asset_id="second", filename="second.bin")
    first_source = tmp_path / "first.bin"
    second_source = tmp_path / "second.bin"
    first_source.write_bytes(b"verified asset")
    second_source.write_bytes(b"invalid asset!")
    cache_root = tmp_path / "cache"

    with pytest.raises(AssetAdmissionError, match="checksum mismatch for source second"):
        ExternalAssetImporter(assets=[first, second], cache_root=cache_root).import_sources(
            {"first": first_source, "second": second_source}
        )

    assert not (cache_root / "profile").exists()
    assert not list(cache_root.glob(".*.part"))


@pytest.mark.security
def test_external_asset_import_has_no_fallible_verification_after_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = b"verified asset"
    source = tmp_path / "source.bin"
    source.write_bytes(content)
    cache_root = tmp_path / "cache"
    original_verify = ExternalAssetVerifier.verify

    def reject_post_publish_verify(
        verifier: ExternalAssetVerifier,
    ) -> list:
        if verifier._cache_root.resolve() == cache_root.resolve() and (cache_root / "profile").exists():
            raise AssertionError("verification ran after publication")
        return original_verify(verifier)

    monkeypatch.setattr(ExternalAssetVerifier, "verify", reject_post_publish_verify)

    imported = ExternalAssetImporter(assets=[_asset(content)], cache_root=cache_root).import_sources(
        {"fixture": source}
    )

    assert imported[0].path == cache_root / "profile" / "fixture.bin"


@pytest.mark.security
def test_external_asset_verifier_rejects_checksum_mismatch(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    cached = cache_root / "profile" / "fixture.bin"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"x" * len(b"verified asset"))

    with pytest.raises(AssetAdmissionError, match="checksum mismatch.*fixture"):
        ExternalAssetVerifier(assets=[_asset()], cache_root=cache_root).verify()


@pytest.mark.parametrize("absent", ["the file", "the whole cache"])
def test_external_asset_verifier_reports_an_absent_asset_as_missing(tmp_path: Path, absent: str) -> None:
    """An asset that is not there is missing, and saying "unsafe path" for it misdirects the reader.

    Both spellings of absent used to arrive as `unsafe asset path for <id>`, because `resolve(strict=
    True)` raises `FileNotFoundError` and the handler caught `OSError` whole. That reads as a path-policy
    refusal — an escaping symlink, a directory, a device — and sends somebody looking for a defect in a
    file that simply has not been placed yet. It is the first thing a fresh checkout sees:
    an internally admitted asset cache is ignored by Git, so it does not travel and a verification run
    reports on bytes nobody has put there. The cache root's own absence is the same fact one level up and
    is parametrised here because it resolves in a different call.
    """
    cache_root = tmp_path / "cache"
    if absent == "the file":
        (cache_root / "profile").mkdir(parents=True)

    with pytest.raises(AssetAdmissionError, match="missing asset.*fixture.*profile/fixture.bin"):
        ExternalAssetVerifier(assets=[_asset()], cache_root=cache_root).verify()


@pytest.mark.security
def test_external_asset_verifier_rejects_path_replaced_after_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = tmp_path / "cache"
    candidate = cache_root / "profile" / "fixture.bin"
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(b"verified asset")
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"verified asset")
    original_safe_regular_file = ExternalAssetVerifier.safe_regular_file

    def replace_with_escaping_symlink(root: Path, relative_path: str) -> Path:
        path = original_safe_regular_file(root, relative_path)
        path.unlink()
        path.symlink_to(outside)
        return path

    monkeypatch.setattr(
        ExternalAssetVerifier,
        "safe_regular_file",
        staticmethod(replace_with_escaping_symlink),
    )

    with pytest.raises(AssetAdmissionError, match="unsafe asset path.*fixture"):
        ExternalAssetVerifier(assets=[_asset()], cache_root=cache_root).verify()


def test_external_asset_verifier_allows_contained_regular_symlink(
    tmp_path: Path,
) -> None:
    cache_root = tmp_path / "cache"
    target = cache_root / "profile" / "target.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"verified asset")
    (target.parent / "fixture.bin").symlink_to(target)

    resolved = ExternalAssetVerifier(assets=[_asset()], cache_root=cache_root).verify()

    assert resolved[0].path == target


@pytest.mark.security
@pytest.mark.parametrize("kind", ["escaping_symlink", "directory", "fifo"])
def test_external_asset_verifier_rejects_unsafe_file_policy(tmp_path: Path, kind: str) -> None:
    cache_root = tmp_path / "cache"
    candidate = cache_root / "profile" / "fixture.bin"
    candidate.parent.mkdir(parents=True)
    if kind == "escaping_symlink":
        outside = tmp_path / "outside.bin"
        outside.write_bytes(b"verified asset")
        candidate.symlink_to(outside)
    elif kind == "directory":
        candidate.mkdir()
    else:
        os.mkfifo(candidate)

    with pytest.raises(AssetAdmissionError, match="unsafe asset path.*fixture"):
        ExternalAssetVerifier(assets=[_asset()], cache_root=cache_root).verify()
