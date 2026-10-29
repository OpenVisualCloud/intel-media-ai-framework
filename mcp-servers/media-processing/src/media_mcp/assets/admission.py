from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import shutil
from stat import S_ISREG
from tempfile import TemporaryDirectory
from typing import BinaryIO, Iterator

from media_mcp import paths


class AssetAdmissionError(RuntimeError):
    pass


@dataclass(frozen=True)
class AdmittedAssetSpec:
    asset_id: str
    contained_path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ResolvedExternalAsset:
    asset_id: str
    path: Path
    size_bytes: int
    sha256: str


class ExternalAssetVerifier:
    def __init__(self, *, assets: list[AdmittedAssetSpec], cache_root: Path) -> None:
        self._assets = assets
        self._cache_root = cache_root

    def verify(self) -> list[ResolvedExternalAsset]:
        resolved: list[ResolvedExternalAsset] = []
        for asset in self._assets:
            try:
                path = self.safe_regular_file(
                    self._cache_root, asset.contained_path
                )
                with self.open_regular_file(path) as source:
                    if os.fstat(source.fileno()).st_size != asset.size_bytes:
                        raise AssetAdmissionError(
                            f"size mismatch for {asset.asset_id}"
                        )
                    if self.sha256_stream(source) != asset.sha256:
                        raise AssetAdmissionError(
                            f"checksum mismatch for {asset.asset_id}"
                        )
            except AssetAdmissionError:
                raise
            except FileNotFoundError as error:
                # Separated from the policy refusal below because the remedy is different and the
                # reader has to be able to tell them apart: nothing is wrong with this path, the bytes
                # are not there. An admitted cache is legitimately absent — it is ignored by Git and
                # never travels — so this is the normal message on a tree that has not imported one.
                raise AssetAdmissionError(
                    f"missing asset for {asset.asset_id}: no {asset.contained_path} under"
                    f" {self._cache_root}"
                ) from error
            except (OSError, ValueError) as error:
                raise AssetAdmissionError(
                    f"unsafe asset path for {asset.asset_id}"
                ) from error
            resolved.append(
                ResolvedExternalAsset(
                    asset_id=asset.asset_id,
                    path=path,
                    size_bytes=asset.size_bytes,
                    sha256=asset.sha256,
                )
            )
        return resolved

    @staticmethod
    def safe_regular_file(root: Path, relative_path: str) -> Path:
        return paths.contained_regular_file(root, relative_path, kind="asset")

    @staticmethod
    def sha256_stream(source: BinaryIO) -> str:
        # No cancellation: admission is synchronous and runs on its caller's own thread — the
        # offline preparation command — where `from_thread.check_cancelled()` would raise.
        digest, _ = paths.sha256_stream(source, check_cancelled=False)
        return digest

    @staticmethod
    @contextmanager
    def open_regular_file(path: Path) -> Iterator[BinaryIO]:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            if not S_ISREG(os.fstat(descriptor).st_mode):
                raise ValueError("asset path is not a regular file")
            with os.fdopen(descriptor, "rb") as source:
                descriptor = -1
                yield source
        finally:
            if descriptor >= 0:
                os.close(descriptor)


def create_published_directory(directory: Path) -> Path:
    """Create `directory` and every missing parent, at the published directory mode.

    `mkdir(parents=True)` leaves every directory it creates to the caller's umask, and a cache
    published under a restrictive one verifies on the host while being unreadable to the container's
    unprivileged user — a permission denial deep inside model resolution, far from the command that
    caused it. The mode comes from `media_mcp.paths`, which owns file-access policy, and both
    publishers into the cache go through here so the two cannot drift apart.

    Only directories this call creates are touched. A tree that already exists above the cache root
    belongs to the operator, and widening its modes is not this function's business.
    """
    created: list[Path] = []
    for candidate in (directory, *directory.parents):
        if candidate.exists():
            break
        created.append(candidate)
    directory.mkdir(parents=True, exist_ok=True)
    for candidate in created:
        os.chmod(candidate, paths.PUBLISHED_DIRECTORY_MODE)
    return directory


class ExternalAssetImporter:
    def __init__(self, *, assets: list[AdmittedAssetSpec], cache_root: Path) -> None:
        self._assets = assets
        self._cache_root = cache_root

    def import_sources(
        self, sources: dict[str, Path]
    ) -> list[ResolvedExternalAsset]:
        expected_ids = {asset.asset_id for asset in self._assets}
        if set(sources) != expected_ids:
            raise AssetAdmissionError("sources must contain each admitted asset")

        profile_directory = self._profile_directory()
        with ExitStack() as source_stack:
            verified_sources: dict[str, BinaryIO] = {}
            for asset in self._assets:
                try:
                    source_path = self._regular_source(
                        sources[asset.asset_id], asset.asset_id
                    )
                    source = source_stack.enter_context(
                        ExternalAssetVerifier.open_regular_file(source_path)
                    )
                except (OSError, ValueError) as error:
                    raise AssetAdmissionError(
                        f"unsafe source for {asset.asset_id}"
                    ) from error
                if os.fstat(source.fileno()).st_size != asset.size_bytes:
                    raise AssetAdmissionError(
                        f"size mismatch for source {asset.asset_id}"
                    )
                if ExternalAssetVerifier.sha256_stream(source) != asset.sha256:
                    raise AssetAdmissionError(
                        f"checksum mismatch for source {asset.asset_id}"
                    )
                source.seek(0)
                verified_sources[asset.asset_id] = source

            create_published_directory(self._cache_root)
            resolved_root = self._cache_root.resolve(strict=True)
            published_profile = resolved_root / profile_directory
            if published_profile.exists():
                return ExternalAssetVerifier(
                    assets=self._assets, cache_root=resolved_root
                ).verify()

            with TemporaryDirectory(
                prefix=f".{profile_directory}.", suffix=".part", dir=resolved_root
            ) as staging_directory:
                staging_root = Path(staging_directory)
                try:
                    for asset in self._assets:
                        resolved_parent = self._contained_parent(
                            staging_root, asset.contained_path
                        )
                        destination = (
                            resolved_parent
                            / PurePosixPath(asset.contained_path).name
                        )
                        with destination.open("xb") as output_file:
                            shutil.copyfileobj(
                                verified_sources[asset.asset_id], output_file
                            )
                            # Set the mode on the open descriptor rather than the path, so no
                            # window exists in which the published name is a different file.
                            os.fchmod(output_file.fileno(), paths.PUBLISHED_FILE_MODE)

                    ExternalAssetVerifier(
                        assets=self._assets, cache_root=staging_root
                    ).verify()
                    (staging_root / profile_directory).replace(published_profile)
                except (OSError, ValueError) as error:
                    raise AssetAdmissionError("asset profile import failed") from error

        return [
            ResolvedExternalAsset(
                asset_id=asset.asset_id,
                path=resolved_root / asset.contained_path,
                size_bytes=asset.size_bytes,
                sha256=asset.sha256,
            )
            for asset in self._assets
        ]

    def _profile_directory(self) -> str:
        profile_directories: set[str] = set()
        for asset in self._assets:
            path = PurePosixPath(asset.contained_path)
            if (
                path.is_absolute()
                or ".." in path.parts
                or path.as_posix() != asset.contained_path
                or len(path.parts) < 2
            ):
                raise AssetAdmissionError(
                    f"unsafe destination path for {asset.asset_id}"
                )
            profile_directories.add(path.parts[0])
        if len(profile_directories) != 1:
            raise AssetAdmissionError("assets must share one profile directory")
        return profile_directories.pop()

    @staticmethod
    def _contained_parent(root: Path, relative_path: str) -> Path:
        parent = root
        for part in PurePosixPath(relative_path).parent.parts:
            candidate = parent / part
            candidate.mkdir(exist_ok=True)
            parent = candidate.resolve(strict=True)
            parent.relative_to(root)
            # Every directory published under the profile must stay traversable by the container's
            # unprivileged user; `mkdir` alone leaves that to the umask.
            os.chmod(parent, paths.PUBLISHED_DIRECTORY_MODE)
        return parent

    @staticmethod
    def _regular_source(path: Path, asset_id: str) -> Path:
        try:
            resolved = path.resolve(strict=True)
        except OSError as error:
            raise AssetAdmissionError(f"missing source for {asset_id}") from error
        if not S_ISREG(resolved.stat().st_mode):
            raise AssetAdmissionError(
                f"source is not a regular file for {asset_id}"
            )
        return resolved