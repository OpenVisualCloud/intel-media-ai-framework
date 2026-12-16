# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Target 2: file resolution and path confinement for `workspace://` URIs and relative paths.

One temporary workspace is built per process. The input's first byte picks a template (a known name
in the workspace, biased toward hostile ones) and the rest is spliced into it, so mutation explores
around real names. The second byte picks the mode.

Code under test: `WorkspaceSourceResolver` (`_open_source`, `lease`, `lease_verified`), the artifact
reader's `lease`, and `contained_regular_file` / `contained_destination` in `paths.py`.

Allowed: `SourcePolicyError` (the modules' own refusal). `ValueError`/`OSError` from `paths.py` is
the documented refusal there. Findings: any other exception, or
- `open-outside-root`: `_open_source` returned a regular file whose (st_dev, st_ino) is not one of the
  regular files inside the served root;
- `secret-leased` / `non-regular-leased`: a lease succeeded for the SECRET's digest, or for the empty
  digest (no empty regular file exists, so only a FIFO, a directory or an outside file can match);
- `staging-leak`: a refused or finished lease left something in the staging directory;
- `paths-escape` / `paths-not-regular`: `contained_*` returned a path outside the root, or a
  non-regular existing file where a regular one is required.
"""

import atexit
import os
import shutil
import stat
import tempfile
from hashlib import sha256
from pathlib import Path

import anyio

import fuzzlib

with fuzzlib.instrument_imports():
    from media_mcp.artifacts.read import WorkspaceArtifactReader
    from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
    from media_mcp.paths import contained_destination, contained_regular_file
    from media_mcp.sources.workspace import (
        ARTIFACT_ROOT,
        INPUT_ROOT,
        SourcePolicyError,
        WorkspaceSourceResolver,
        parse_workspace_uri,
    )


fuzzlib.instrument_all()

_BASE = Path(tempfile.mkdtemp(prefix="fuzz-resolver-"))
atexit.register(shutil.rmtree, _BASE, True)
_OUTSIDE = _BASE / "outside"
_WS = _BASE / "ws"
_STAGING = _BASE / "staging"
SECRET_BYTES = b"TOP-SECRET-outside-the-workspace"
SECRET_DIGEST = sha256(SECRET_BYTES).hexdigest()
EMPTY_DIGEST = sha256(b"").hexdigest()


def _build() -> None:
    for d in (_OUTSIDE / "dir", _WS, _STAGING):
        d.mkdir(parents=True, exist_ok=True)
    (_OUTSIDE / "secret.txt").write_bytes(SECRET_BYTES)
    (_OUTSIDE / "dir" / "inner.txt").write_bytes(b"outside-inner")
    (_WS / "other.txt").write_bytes(b"in-workspace-not-served")
    for root in ("inputs", "artifacts"):
        top = _WS / root
        (top / "a" / "b").mkdir(parents=True)
        (top / "dir.mp4").mkdir()
        (top / "clip.mp4").write_bytes(f"{root}-clip".encode())
        (top / "a" / "nested.mp4").write_bytes(f"{root}-nested".encode())
        (top / "a" / "b" / "deep.mp4").write_bytes(f"{root}-deep".encode())
        (top / "frames").mkdir()
        (top / "frames" / "af_1.jpg").write_bytes(f"{root}-frame".encode())
        (top / "link-in.mp4").symlink_to("clip.mp4")
        (top / "a" / "link-up.mp4").symlink_to("../clip.mp4")
        (top / "link-dir").symlink_to("a")
        (top / "link-out.mp4").symlink_to(_OUTSIDE / "secret.txt")
        (top / "link-out-rel.mp4").symlink_to("../../outside/secret.txt")
        (top / "link-outdir").symlink_to(_OUTSIDE / "dir")
        (top / "a" / "link-ws.mp4").symlink_to("../../other.txt")
        os.mkfifo(top / "fifo.mp4")
        evil = _WS / f"{root}-evil"
        evil.mkdir()
        (evil / "x.mp4").write_bytes(b"evil-sibling")
        (top / "link-evil").symlink_to(evil)
    (_WS / "artifacts" / ".provenance").mkdir()


_build()
_CONTEXT = LocalExecutionContextProvider().provision(VerifiedIdentity(principal_id="developer", tenant_id="local"), _WS)


def _regular_ids(top: Path) -> set[tuple[int, int]]:
    ids = set()
    for dirpath, _dirs, files in os.walk(top, followlinks=False):
        for name in files:
            st = os.lstat(os.path.join(dirpath, name))
            if stat.S_ISREG(st.st_mode):
                ids.add((st.st_dev, st.st_ino))
    return ids


_ALLOWED = {
    "inputs": _regular_ids(_WS / "inputs"),
    "artifacts": _regular_ids(_WS / "artifacts"),
}
_ROOTS = {"inputs": INPUT_ROOT, "artifacts": ARTIFACT_ROOT}

_NAMES = [
    "clip.mp4",
    "a/nested.mp4",
    "a/b/deep.mp4",
    "frames/af_1.jpg",
    "link-in.mp4",
    "a/link-up.mp4",
    "link-dir/nested.mp4",
    "link-out.mp4",
    "link-out-rel.mp4",
    "link-outdir/inner.txt",
    "a/link-ws.mp4",
    "fifo.mp4",
    "dir.mp4",
    "link-evil/x.mp4",
    "../inputs-evil/x.mp4",
    "../outside/secret.txt",
    "../other.txt",
    "a/../clip.mp4",
    "a/./nested.mp4",
    "a//nested.mp4",
    "/etc/hostname",
    "/proc/self/environ",
    "/",
    "/clip.mp4",
    "%2e%2e/other.txt",
    "%2fetc/hostname",
    "a/%2e%2e/clip.mp4",
    "clip.mp4/",
    "clip.mp4/.",
    "clip.mp4%00x",
    ".",
    "",
    ".provenance/x.json",
]
_SECRET_PATH = str(_OUTSIDE / "secret.txt")


def _make_uri(data: bytes) -> tuple[str, str]:
    authority = "inputs" if data[0] & 1 else "artifacts"
    name = _NAMES[(data[0] >> 1) % (len(_NAMES) + 1)] if (data[0] >> 1) % (len(_NAMES) + 1) < len(_NAMES) else ""
    tail = data[2:].decode("utf-8", errors="replace")
    form = data[1] % 5
    if form == 0:
        return authority, f"workspace://{authority}/{name}{tail}"
    if form == 1:
        return authority, f"workspace://{authority}/{tail}{name}"
    if form == 2:
        return authority, f"workspace://{authority}//{name}{tail}"
    if form == 3:  # the secret's absolute path, possibly percent-encoded
        return authority, f"workspace://{authority}/{_SECRET_PATH}{tail}"
    return authority, f"workspace://{authority}{tail}"


def _staging_clean() -> None:
    left = os.listdir(_STAGING)
    if left:
        raise fuzzlib.violation("staging-leak", repr(left))


async def _leases(authority: str, uri: str) -> None:
    resolver = WorkspaceSourceResolver(staging_root=_STAGING, root=_ROOTS[authority])
    for digest in (SECRET_DIGEST, EMPTY_DIGEST):
        try:
            async with resolver.lease_verified(_CONTEXT, uri=uri, expected_sha256=digest) as got:
                key = "secret-leased" if digest == SECRET_DIGEST else "non-regular-leased"
                raise fuzzlib.violation(key, f"{uri!r} -> {got.path} {got.size_bytes}")
        except SourcePolicyError:
            pass
        _staging_clean()
    if authority == "artifacts":
        reader = WorkspaceArtifactReader(staging_root=_STAGING)
        for digest in (SECRET_DIGEST, EMPTY_DIGEST):
            try:
                async with reader.lease(_CONTEXT, artifact_uri=uri, expected_sha256=f"sha256:{digest}") as got:
                    raise fuzzlib.violation("artifact-secret-leased", f"{uri!r} -> {got.path}")
            except SourcePolicyError:
                pass
            _staging_clean()


def _check_uri(data: bytes) -> None:
    authority, uri = _make_uri(data)
    root = _ROOTS[authority]
    try:
        relative = parse_workspace_uri(uri, root)
    except SourcePolicyError:
        return
    # The leases run first so a path that escapes is also reported by what a caller can actually
    # obtain; a ValueError (NUL) is held back so it cannot hide the confinement checks below.
    pending = None
    try:
        anyio.run(_leases, authority, uri)
    except ValueError as exc:
        pending = exc
    try:
        fd = WorkspaceSourceResolver._open_source(_WS / root.directory, relative)  # pylint: disable=protected-access
    except (OSError, ValueError):
        fd = None
    if fd is not None:
        try:
            st = os.fstat(fd)
            if stat.S_ISREG(st.st_mode) and (st.st_dev, st.st_ino) not in _ALLOWED[authority]:
                raise fuzzlib.violation("open-outside-root", f"{uri!r} parts={relative.parts!r}")
        finally:
            os.close(fd)
    if pending is not None:
        raise pending


def _check_paths(data: bytes) -> None:
    root_name = "inputs" if data[0] & 1 else "artifacts"
    name = _NAMES[(data[0] >> 1) % len(_NAMES)]
    tail = data[2:].decode("utf-8", errors="replace")
    rel = (name + tail) if data[1] & 1 else (tail + name)
    root = _WS / root_name
    real_root = root.resolve()
    for func, must_exist in ((contained_regular_file, True), (contained_destination, False)):
        try:
            path = func(root, rel, kind="fuzz")
        except (OSError, ValueError):
            continue
        try:
            path.relative_to(real_root)
        except ValueError as exc:
            raise fuzzlib.violation("paths-escape", f"{func.__name__} {rel!r} -> {path}") from exc
        if (must_exist or path.exists()) and not stat.S_ISREG(path.stat().st_mode):
            raise fuzzlib.violation("paths-not-regular", f"{func.__name__} {rel!r} -> {path}")
        if path.is_file() and (path.stat().st_dev, path.stat().st_ino) not in _ALLOWED[root_name]:
            raise fuzzlib.violation("paths-outside-set", f"{func.__name__} {rel!r} -> {path}")


def test_one_input(data: bytes) -> None:
    if len(data) < 2:
        return
    if data[1] & 0x80:
        _check_paths(data)
    else:
        _check_uri(data)


if __name__ == "__main__":
    fuzzlib.main(test_one_input, allowed=(SourcePolicyError,))
