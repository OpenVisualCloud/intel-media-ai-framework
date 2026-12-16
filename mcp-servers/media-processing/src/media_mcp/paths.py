# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Verified file access: contained-path policy and streamed SHA-256.

Path policy is one rule with three parts — fully resolve the path, assert it stays inside the
intended root, and require a regular file. It lives here once so that changing the rule changes
every `resolve`-based caller together, and so a single test file can cover every case the rule
names. The descriptor-walking variants in `sources/workspace.py` and `artifacts/workspace.py`
deliberately stay separate: they open each component with `O_NOFOLLOW` and hand back descriptors,
which is a stronger and differently shaped rule rather than a copy of this one.

Streamed hashing lives beside it because the two always appear together. **Whether a hashing loop
observes cancellation is a per-call-site decision, never a default.** `from_thread.check_cancelled()`
raises outside an AnyIO worker thread, so a synchronous caller must pass `check_cancelled=False`;
a caller on a worker thread launched with `abandon_on_cancel=False` should pass `True`, or a
cancelled request keeps reading to the end of the file before its coroutine can return.
"""

from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from stat import S_ISREG
from typing import BinaryIO

from anyio import from_thread

CHUNK_BYTES = 1024 * 1024

# Every path that publishes bytes into the model cache sets these explicitly rather than inheriting
# the operator's umask. The cache is mounted read-only into the pinned image, whose process runs as
# an unprivileged user owning none of those files, so a restrictive umask otherwise produces a cache
# that verifies on the host and is unreadable in the container. Both publishers — asset admission
# and model acquisition — read the policy from here so it cannot drift apart between them.
PUBLISHED_FILE_MODE = 0o644
PUBLISHED_DIRECTORY_MODE = 0o755


def contained_regular_file(root: Path, relative_path: str, *, kind: str) -> Path:
    """Resolve `relative_path` inside `root` and require an existing regular file.

    A contained symlink to a regular file is legitimate and resolves to its target; a link
    escaping the root, a directory, and a special file all raise. `kind` names the subject in the
    failure message, which callers translate into their own domain error.
    """
    resolved_root = root.resolve(strict=True)
    path = (resolved_root / relative_path).resolve(strict=True)
    path.relative_to(resolved_root)
    _require_regular_file(path, kind=kind)
    return path


def contained_destination(root: Path, relative_path: str, *, kind: str) -> Path:
    """Resolve a contained target that need not exist yet.

    Acquisition resolves a destination before the bytes are there, so existence cannot be part of
    the rule. The other two parts still are: containment always, and a regular file whenever
    something already occupies the resolved location.
    """
    resolved_root = root.resolve()
    path = (resolved_root / relative_path).resolve()
    path.relative_to(resolved_root)
    if path.exists():
        _require_regular_file(path, kind=kind)
    return path


def _require_regular_file(path: Path, *, kind: str) -> None:
    if not S_ISREG(path.stat().st_mode):
        raise ValueError(f"{kind} path is not a regular file")


def sha256_stream(
    source: BinaryIO,
    *,
    check_cancelled: bool,
    on_chunk: Callable[[bytes, int], None] | None = None,
) -> tuple[str, int]:
    """Hash `source` in bounded chunks, returning its hex digest and byte count.

    `on_chunk` receives each chunk together with the running total that includes it, before the
    digest absorbs it, so a caller can copy the bytes onward or enforce a size ceiling by raising.
    See the module docstring for `check_cancelled`.
    """
    digest = sha256()
    size_bytes = 0
    while True:
        if check_cancelled:
            from_thread.check_cancelled()
        chunk = source.read(CHUNK_BYTES)
        if check_cancelled:
            from_thread.check_cancelled()
        if not chunk:
            break
        size_bytes += len(chunk)
        if on_chunk is not None:
            on_chunk(chunk, size_bytes)
        digest.update(chunk)
    return digest.hexdigest(), size_bytes


def sha256_path(path: Path, *, check_cancelled: bool) -> str:
    """Hash the file at `path`. Prefer `sha256_stream` where a descriptor is already open."""
    with path.open("rb") as source:
        return sha256_stream(source, check_cancelled=check_cancelled)[0]
