# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

import logging
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from threading import Event, get_ident

import anyio
import anyio.to_thread
import pytest

import media_mcp.paths as media_paths
import media_mcp.sources.workspace as workspace_module
from media_mcp.contracts.source import SourceRef
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.sources.workspace import SourcePolicyError, WorkspaceSourceResolver


@pytest.mark.security
@pytest.mark.anyio
async def test_workspace_root_symlink_checksum_and_size_limits(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "clip.mp4"
    source_path.write_bytes(b"mp4")
    digest = sha256(b"mp4").hexdigest()
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    resolver = WorkspaceSourceResolver(max_source_bytes=3)

    async with resolver.lease(
        context,
        SourceRef(
            uri="workspace://inputs/clip.mp4",
            expected_sha256=digest,
        ),
    ) as resolved:
        snapshot_path = resolved.path
        assert snapshot_path != source_path
        assert snapshot_path.read_bytes() == b"mp4"
        assert resolved.source_id == f"sha256:{digest}"
        assert resolved.size_bytes == 3

    assert not snapshot_path.exists()

    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"mp4")
    (input_root / "linked.mp4").symlink_to(outside)

    rejected = [
        ("workspace://inputs/../outside.mp4", digest, "SOURCE_UNAVAILABLE"),
        ("workspace://inputs/linked.mp4", digest, "SOURCE_UNAVAILABLE"),
        ("workspace://inputs", digest, "SOURCE_UNAVAILABLE"),
        ("workspace://inputs/clip.mp4", "0" * 64, "SOURCE_CHECKSUM_MISMATCH"),
    ]

    for uri, expected_sha256, expected_code in rejected:
        with pytest.raises(SourcePolicyError) as error:
            async with resolver.lease(
                context,
                SourceRef(uri=uri, expected_sha256=expected_sha256),
            ):
                pass
        assert error.value.code == expected_code
        assert str(tmp_path) not in str(error.value)

    source_path.write_bytes(b"oversized")
    with pytest.raises(SourcePolicyError) as error:
        async with resolver.lease(
            context,
            SourceRef(
                uri="workspace://inputs/clip.mp4",
                expected_sha256=sha256(b"oversized").hexdigest(),
            ),
        ):
            pass
    assert error.value.code == "SOURCE_LIMIT_EXCEEDED"


@pytest.mark.security
@pytest.mark.anyio
@pytest.mark.parametrize(
    "path_part",
    [
        "/{outside}",  # `//` once parsed as an absolute path and opened from `/`
        "%2F{outside}",  # the same separator, percent-encoded
        "nested//clip.mp4",  # pathlib would silently collapse the empty segment
        "nested/clip.mp4/",
        "clip%00.mp4",
        "clip%0A.mp4",
        "clip%7F.mp4",
        "nested/cl\nip.mp4",  # urlsplit drops a raw newline or tab, so the parser checks the raw URI too
        "nested/cl\tip.mp4",
        "nested/clip.mp4?",
        "nested/clip.mp4#",
        "nested/clip.mp4?#",
        "nested%2fclip.mp4",
        "clip%ff.mp4",
    ],
)
async def test_uris_that_are_not_plain_relative_names_never_leave_the_root(tmp_path, path_part) -> None:
    """Found by tests/fuzz/fuzz_source_resolver.py: every URI here is refused before anything is opened,
    including the ones that name a real file outside the workspace with its correct digest."""
    workspace_root = tmp_path / "workspace"
    (workspace_root / "inputs" / "nested").mkdir(parents=True)
    (workspace_root / "inputs" / "nested" / "clip.mp4").write_bytes(b"mp4")
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside")
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace_root
    )
    uri = "workspace://inputs/" + path_part.format(outside=str(outside).lstrip("/"))
    digest = sha256(b"outside" if "{outside}" in path_part else b"mp4").hexdigest()

    with pytest.raises(SourcePolicyError) as error:
        async with WorkspaceSourceResolver().lease(context, SourceRef(uri=uri, expected_sha256=digest)):
            pass
    assert error.value.code == "SOURCE_UNAVAILABLE"
    assert str(tmp_path) not in str(error.value)


@pytest.mark.security
@pytest.mark.parametrize(
    "uri",
    [
        "workspace://[inputs/clip.mp4",
        "workspace://inputs]/clip.mp4",
        " workspace://inputs/clip.mp4",
        "WORKSPACE://inputs/clip.mp4",
        "workspace://inputs/a\ud800b.mp4",
    ],
)
def test_a_malformed_authority_is_a_refusal_not_a_value_error(uri) -> None:
    with pytest.raises(SourcePolicyError) as error:
        workspace_module.parse_workspace_uri(uri, workspace_module.INPUT_ROOT)
    assert error.value.code == "SOURCE_UNAVAILABLE"


@pytest.mark.security
@pytest.mark.parametrize(
    "hostile",
    [
        PurePosixPath("/etc/passwd"),
        PurePosixPath("//etc/passwd"),
        PurePosixPath("a/../b"),
        PurePosixPath("."),
        PurePosixPath("a\x00b"),
    ],
)
def test_open_source_refuses_hostile_paths_directly(tmp_path, hostile: PurePosixPath) -> None:
    input_root = tmp_path / "inputs"
    input_root.mkdir()
    with pytest.raises(SourcePolicyError) as error:
        WorkspaceSourceResolver._open_source(input_root, hostile)  # pylint: disable=protected-access
    assert error.value.code == "SOURCE_UNAVAILABLE"


@pytest.mark.security
@pytest.mark.anyio
async def test_verified_snapshot_isolated_from_hard_link_mutation(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    original_bytes = b"verified"
    source_path = input_root / "clip.mp4"
    source_path.write_bytes(original_bytes)
    mutation_path = input_root / "mutation-link.mp4"
    mutation_path.hardlink_to(source_path)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    staging_root = tmp_path / "source-staging"
    staging_root.mkdir(mode=0o700)
    resolver = WorkspaceSourceResolver(
        max_source_bytes=1024,
        staging_root=staging_root,
    )

    async with resolver.lease(
        context,
        SourceRef(
            uri="workspace://inputs/clip.mp4",
            expected_sha256=sha256(original_bytes).hexdigest(),
        ),
    ) as resolved:
        snapshot_path = resolved.path
        snapshot_root = snapshot_path.parent
        assert snapshot_root.parent == staging_root
        assert snapshot_root.stat().st_mode & 0o777 == 0o700
        with pytest.raises(ValueError):
            snapshot_path.relative_to(input_root)
        with pytest.raises(SourcePolicyError) as inaccessible:
            async with resolver.lease(
                context,
                SourceRef(
                    uri=(f"workspace://inputs/{snapshot_root.name}/{snapshot_path.name}"),
                    expected_sha256=resolved.sha256,
                ),
            ):
                pass
        assert inaccessible.value.code == "SOURCE_NOT_FOUND"
        mutation_path.write_bytes(b"mutated!")
        assert source_path.read_bytes() == b"mutated!"
        assert snapshot_path.read_bytes() == original_bytes
        assert snapshot_path.stat().st_mode & 0o222 == 0

    assert not snapshot_path.exists()
    assert not snapshot_root.exists()
    assert staging_root.exists()


@pytest.mark.security
@pytest.mark.anyio
@pytest.mark.parametrize("symlink_location", ["input-root", "intermediate"])
async def test_symlinked_source_directories_fail_closed(tmp_path, symlink_location) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    outside_root = tmp_path / "outside"
    outside_root.mkdir()
    (outside_root / "clip.mp4").write_bytes(b"verified")
    input_root = workspace_root / "inputs"
    if symlink_location == "input-root":
        input_root.symlink_to(outside_root, target_is_directory=True)
        source_uri = "workspace://inputs/clip.mp4"
    else:
        input_root.mkdir()
        (input_root / "nested").symlink_to(outside_root, target_is_directory=True)
        source_uri = "workspace://inputs/nested/clip.mp4"
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    resolver = WorkspaceSourceResolver(
        max_source_bytes=1024,
        staging_root=tmp_path,
    )

    with pytest.raises(SourcePolicyError) as error:
        async with resolver.lease(
            context,
            SourceRef(
                uri=source_uri,
                expected_sha256=sha256(b"verified").hexdigest(),
            ),
        ):
            pass

    assert error.value.code == "SOURCE_UNAVAILABLE"
    assert str(tmp_path) not in str(error.value)


@pytest.mark.security
@pytest.mark.anyio
async def test_mutation_during_snapshot_copy_cannot_produce_unverified_bytes(tmp_path, monkeypatch) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    original_bytes = b"a" * (1024 * 1024) + b"b" * (1024 * 1024)
    mutated_bytes = b"c" * len(original_bytes)
    source_path = input_root / "clip.mp4"
    source_path.write_bytes(original_bytes)
    mutation_path = input_root / "mutation-link.mp4"
    mutation_path.hardlink_to(source_path)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    staging_root = tmp_path / "source-staging"
    staging_root.mkdir(mode=0o700)
    resolver = WorkspaceSourceResolver(
        max_source_bytes=len(original_bytes),
        staging_root=staging_root,
    )
    real_fdopen = workspace_module.os.fdopen

    class MutatingReader:
        def __init__(self, source_file) -> None:
            self._source_file = source_file
            self._mutated = False

        def __enter__(self):
            self._source_file.__enter__()
            return self

        def __exit__(self, *args):
            return self._source_file.__exit__(*args)

        def read(self, size: int) -> bytes:
            chunk = self._source_file.read(size)
            if chunk and not self._mutated:
                self._mutated = True
                mutation_path.write_bytes(mutated_bytes)
            return chunk

    monkeypatch.setattr(
        workspace_module.os,
        "fdopen",
        lambda *args, **kwargs: MutatingReader(real_fdopen(*args, **kwargs)),
    )
    source = SourceRef(
        uri="workspace://inputs/clip.mp4",
        expected_sha256=sha256(original_bytes).hexdigest(),
    )

    try:
        async with resolver.lease(context, source) as resolved:
            assert resolved.sha256 == source.expected_sha256
            assert resolved.path.read_bytes() == original_bytes
    except SourcePolicyError as error:
        assert error.code == "SOURCE_CHECKSUM_MISMATCH"

    assert list(staging_root.iterdir()) == []


@pytest.mark.anyio
async def test_failed_snapshot_cleanup_retries_transient_removal_failure(tmp_path, monkeypatch, caplog) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    (input_root / "clip.mp4").write_bytes(b"verified")
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    staging_root = tmp_path / "source-staging"
    staging_root.mkdir(mode=0o700)
    resolver = WorkspaceSourceResolver(
        max_source_bytes=1024,
        staging_root=staging_root,
    )
    real_rmtree = workspace_module.rmtree
    removal_attempts = 0

    def remove_after_transient_failure(path, *args, **kwargs) -> None:
        nonlocal removal_attempts
        removal_attempts += 1
        if removal_attempts == 1:
            raise OSError("injected transient cleanup failure")
        real_rmtree(path, *args, **kwargs)

    caplog.set_level(logging.WARNING, logger=workspace_module.__name__)
    monkeypatch.setattr(workspace_module, "rmtree", remove_after_transient_failure)

    with pytest.raises(SourcePolicyError) as error:
        async with resolver.lease(
            context,
            SourceRef(
                uri="workspace://inputs/clip.mp4",
                expected_sha256="0" * 64,
            ),
        ):
            pass

    assert error.value.code == "SOURCE_CHECKSUM_MISMATCH"
    assert removal_attempts == 2
    assert caplog.messages == []
    assert list(staging_root.iterdir()) == []


@pytest.mark.anyio
async def test_failed_snapshot_cleanup_warns_after_persistent_removal_failure(tmp_path, monkeypatch, caplog) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    (input_root / "clip.mp4").write_bytes(b"verified")
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    staging_root = tmp_path / "source-staging"
    staging_root.mkdir(mode=0o700)
    resolver = WorkspaceSourceResolver(
        max_source_bytes=1024,
        staging_root=staging_root,
    )
    real_rmtree = workspace_module.rmtree
    removal_attempts = 0

    def fail_removal(path, *args, **kwargs) -> None:
        nonlocal removal_attempts
        removal_attempts += 1
        raise OSError(f"injected persistent cleanup failure: {path}")

    caplog.set_level(logging.WARNING, logger=workspace_module.__name__)
    monkeypatch.setattr(workspace_module, "rmtree", fail_removal)

    with pytest.raises(SourcePolicyError) as error:
        async with resolver.lease(
            context,
            SourceRef(
                uri="workspace://inputs/clip.mp4",
                expected_sha256="0" * 64,
            ),
        ):
            pass

    assert error.value.code == "SOURCE_CHECKSUM_MISMATCH"
    assert removal_attempts == 2
    assert caplog.messages == ["Source snapshot cleanup failed."]
    assert str(tmp_path) not in caplog.text
    leaked_roots = list(staging_root.iterdir())
    assert len(leaked_roots) == 1
    assert (leaked_roots[0] / "source.partial").read_bytes() == b"verified"
    monkeypatch.setattr(workspace_module, "rmtree", real_rmtree)
    real_rmtree(leaked_roots[0])


@pytest.mark.anyio
async def test_verified_snapshot_cleans_up_after_failure_and_cancellation(
    tmp_path,
) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "clip.mp4"
    source_path.write_bytes(b"verified")
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    resolver = WorkspaceSourceResolver(max_source_bytes=1024)
    source = SourceRef(
        uri="workspace://inputs/clip.mp4",
        expected_sha256=sha256(b"verified").hexdigest(),
    )

    failed_path: Path | None = None
    with pytest.raises(RuntimeError, match="consumer failed"):
        async with resolver.lease(context, source) as resolved:
            failed_path = resolved.path
            raise RuntimeError("consumer failed")
    assert failed_path is not None
    assert not failed_path.exists()
    assert not failed_path.parent.exists()

    cancelled_path: Path | None = None
    with anyio.CancelScope() as cancel_scope:
        async with resolver.lease(context, source) as resolved:
            cancelled_path = resolved.path
            cancel_scope.cancel()
            await anyio.sleep(0)
    assert cancel_scope.cancelled_caught is True
    assert cancelled_path is not None
    assert not cancelled_path.exists()
    assert not cancelled_path.parent.exists()


@pytest.mark.anyio
async def test_source_snapshot_copy_runs_without_blocking_event_loop(tmp_path) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "clip.mp4"
    source_path.write_bytes(b"verified")
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    worker_started = Event()
    worker_release = Event()

    class ControlledResolver(WorkspaceSourceResolver):
        worker_thread_id: int | None = None

        def _create_snapshot(self, *args, **kwargs):
            self.worker_thread_id = get_ident()
            worker_started.set()
            assert worker_release.wait(timeout=5)
            return super()._create_snapshot(*args, **kwargs)

    resolver = ControlledResolver(max_source_bytes=1024)
    source = SourceRef(
        uri="workspace://inputs/clip.mp4",
        expected_sha256=sha256(b"verified").hexdigest(),
    )
    finished = anyio.Event()

    async def acquire_snapshot() -> None:
        async with resolver.lease(context, source):
            pass
        finished.set()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(acquire_snapshot)
        assert await anyio.to_thread.run_sync(worker_started.wait, 5)
        event_loop_thread_id = get_ident()
        assert resolver.worker_thread_id != event_loop_thread_id
        assert finished.is_set() is False
        worker_release.set()
        await finished.wait()


@pytest.mark.anyio
async def test_source_snapshot_copy_observes_cancellation_and_cleans_partial(tmp_path, monkeypatch) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "clip.mp4"
    source_path.write_bytes(b"verified")
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    staging_root = tmp_path / "source-staging"
    staging_root.mkdir(mode=0o700)
    resolver = WorkspaceSourceResolver(
        max_source_bytes=1024,
        staging_root=staging_root,
    )
    copy_active = Event()
    copy_release = Event()
    real_fdopen = workspace_module.os.fdopen

    class ControlledReader:
        def __init__(self, source_file) -> None:
            self._source_file = source_file

        def __enter__(self):
            self._source_file.__enter__()
            return self

        def __exit__(self, *args):
            return self._source_file.__exit__(*args)

        def read(self, size: int) -> bytes:
            copy_active.set()
            assert copy_release.wait(timeout=5)
            return self._source_file.read(size)

    monkeypatch.setattr(
        workspace_module.os,
        "fdopen",
        lambda *args, **kwargs: ControlledReader(real_fdopen(*args, **kwargs)),
    )
    source = SourceRef(
        uri="workspace://inputs/clip.mp4",
        expected_sha256=sha256(b"verified").hexdigest(),
    )
    scope_ready = anyio.Event()
    finished = anyio.Event()
    cancel_scope: anyio.CancelScope | None = None
    lease_yielded = False

    async def acquire_snapshot() -> None:
        nonlocal cancel_scope, lease_yielded
        with anyio.CancelScope() as scope:
            cancel_scope = scope
            scope_ready.set()
            async with resolver.lease(context, source):
                lease_yielded = True
        finished.set()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(acquire_snapshot)
        await scope_ready.wait()
        assert await anyio.to_thread.run_sync(copy_active.wait, 5)
        assert cancel_scope is not None
        cancel_scope.cancel()
        copy_release.set()
        await finished.wait()

    assert lease_yielded is False
    assert list(staging_root.iterdir()) == []


@pytest.mark.security
@pytest.mark.anyio
async def test_source_snapshot_copy_observes_timeout_and_cleans_partial(tmp_path, monkeypatch) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "clip.mp4"
    source_path.write_bytes(b"verified")
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    staging_root = tmp_path / "source-staging"
    staging_root.mkdir(mode=0o700)
    resolver = WorkspaceSourceResolver(
        max_source_bytes=2 * 1024 * 1024 * 1024,
        staging_root=staging_root,
    )
    copy_active = Event()
    stop_copy = Event()
    real_fdopen = workspace_module.os.fdopen

    class ControlledReader:
        def __init__(self, source_file) -> None:
            self._source_file = source_file

        def __enter__(self):
            self._source_file.__enter__()
            return self

        def __exit__(self, *args):
            return self._source_file.__exit__(*args)

        def read(self, size: int) -> bytes:
            copy_active.set()
            return b"" if stop_copy.is_set() else b"x"

    monkeypatch.setattr(
        workspace_module.os,
        "fdopen",
        lambda *args, **kwargs: ControlledReader(real_fdopen(*args, **kwargs)),
    )
    source = SourceRef(
        uri="workspace://inputs/clip.mp4",
        expected_sha256=sha256(b"verified").hexdigest(),
    )
    finished = anyio.Event()
    timed_out = False
    deadlines: list[anyio.CancelScope] = []

    async def acquire_snapshot() -> None:
        nonlocal timed_out
        try:
            with anyio.fail_after(None) as deadline:
                deadlines.append(deadline)
                async with resolver.lease(context, source):
                    pytest.fail("a timed-out snapshot lease must not yield")
        except TimeoutError:
            timed_out = True
        finally:
            finished.set()

    deadline_observed: anyio.CancelScope | None = None
    async with anyio.create_task_group() as task_group:
        task_group.start_soon(acquire_snapshot)
        assert await anyio.to_thread.run_sync(copy_active.wait, 5)
        # The deadline runs out only once the copy is under way. A fixed 0.05 s budget also covered
        # reaching the copy thread, so a loaded host could spend it first, and the copy then never
        # started at all.
        deadlines[0].deadline = anyio.current_time()
        # The deadline must be observed *between chunks*, while the reader still has bytes
        # to give: `stop_copy` is set only after this wait returns, so a copy loop that
        # skipped its cancellation checks could never finish here and the guard would fire.
        #
        # The guard is a deadlock breaker, not a promptness bound. Do not tighten it. The
        # reader above returns one byte per call to keep the size limit out of the way, so
        # the copy thread is a pure-Python loop that holds the GIL; how quickly the event
        # loop then gets scheduled to fire the deadline is CPython's hand-off behaviour, not
        # this repository's. Measured latency is under 1 ms in the median and has been seen
        # above 6 s on an idle 256-core host.
        with anyio.move_on_after(30) as deadline_observed:
            await finished.wait()
        stop_copy.set()
        await finished.wait()

    assert deadline_observed is not None
    assert deadline_observed.cancel_called is False
    assert timed_out is True
    assert list(staging_root.iterdir()) == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "failure_point",
    ["mkdtemp", "open", "write", "fsync", "chmod", "replace"],
)
async def test_staging_os_errors_are_mapped_to_source_unavailable(tmp_path, monkeypatch, failure_point) -> None:
    workspace_root = tmp_path / "workspace"
    input_root = workspace_root / "inputs"
    input_root.mkdir(parents=True)
    source_path = input_root / "clip.mp4"
    source_path.write_bytes(b"verified")
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"),
        workspace_root,
    )
    staging_root = tmp_path / "source-staging"
    staging_root.mkdir(mode=0o700)
    resolver = WorkspaceSourceResolver(
        max_source_bytes=1024,
        staging_root=staging_root,
    )
    real_path_open = Path.open

    class FailingWriter:
        def __init__(self, snapshot_file) -> None:
            self._snapshot_file = snapshot_file

        def __enter__(self):
            self._snapshot_file.__enter__()
            return self

        def __exit__(self, *args):
            return self._snapshot_file.__exit__(*args)

        def write(self, chunk: bytes) -> int:
            raise OSError("injected staging write failure")

    if failure_point == "mkdtemp":
        monkeypatch.setattr(
            workspace_module,
            "mkdtemp",
            lambda *args, **kwargs: (_ for _ in ()).throw(OSError("injected staging creation failure")),
        )
    elif failure_point == "open":
        monkeypatch.setattr(
            Path,
            "open",
            lambda path, *args, **kwargs: (
                (_ for _ in ()).throw(OSError("injected staging open failure"))
                if path.name == "source.partial"
                else real_path_open(path, *args, **kwargs)
            ),
        )
    elif failure_point == "write":
        monkeypatch.setattr(
            Path,
            "open",
            lambda path, *args, **kwargs: (
                FailingWriter(real_path_open(path, *args, **kwargs))
                if path.name == "source.partial"
                else real_path_open(path, *args, **kwargs)
            ),
        )
    elif failure_point == "fsync":
        monkeypatch.setattr(
            workspace_module.os,
            "fsync",
            lambda *args: (_ for _ in ()).throw(OSError("injected staging fsync failure")),
        )
    elif failure_point == "chmod":
        monkeypatch.setattr(
            Path,
            "chmod",
            lambda *args, **kwargs: (_ for _ in ()).throw(OSError("injected staging chmod failure")),
        )
    else:
        monkeypatch.setattr(
            Path,
            "replace",
            lambda *args, **kwargs: (_ for _ in ()).throw(OSError("injected staging rename failure")),
        )

    with pytest.raises(SourcePolicyError) as error:
        async with resolver.lease(
            context,
            SourceRef(
                uri="workspace://inputs/clip.mp4",
                expected_sha256=sha256(b"verified").hexdigest(),
            ),
        ):
            pass

    assert error.value.code == "SOURCE_UNAVAILABLE"
    assert str(tmp_path) not in str(error.value)
    assert list(staging_root.iterdir()) == []


@pytest.mark.security
def test_source_size_limit_defaults_to_the_profile_ceiling() -> None:
    # The media operating envelope in `docs/using/contract-semantics.md` freezes a 2 GiB source
    # ceiling. Before this default existed, an integrator wiring the resolver from that profile
    # either got a `TypeError` or picked a limit of their own, and nothing in `src/` carried the
    # documented figure.
    assert workspace_module.DEFAULT_MAX_SOURCE_BYTES == 2 * 1024 * 1024 * 1024
    assert WorkspaceSourceResolver()._max_source_bytes == workspace_module.DEFAULT_MAX_SOURCE_BYTES
    assert WorkspaceSourceResolver(max_source_bytes=1024)._max_source_bytes == 1024


def test_streamed_hashing_reports_the_running_total_before_the_digest() -> None:
    # The snapshot copy depends on this ordering: the size ceiling is enforced against the total
    # that includes the chunk, and the chunk is staged, before the digest absorbs it.
    observed: list[tuple[bytes, int]] = []
    content = b"x" * (media_paths.CHUNK_BYTES + 7)

    checksum, size_bytes = media_paths.sha256_stream(
        BytesIO(content),
        check_cancelled=False,
        on_chunk=lambda chunk, total: observed.append((chunk, total)),
    )

    assert checksum == sha256(content).hexdigest()
    assert size_bytes == len(content)
    assert [total for _, total in observed] == [media_paths.CHUNK_BYTES, len(content)]
    assert b"".join(chunk for chunk, _ in observed) == content


def test_streamed_hashing_refuses_cancellation_checks_off_a_worker_thread() -> None:
    # Why `check_cancelled` is a per-call-site decision rather than a default: the synchronous
    # callers (asset admission, the model preparation command) have no AnyIO worker thread to
    # check against, so requesting it there would fail rather than protect anything.
    with pytest.raises(RuntimeError):
        media_paths.sha256_stream(BytesIO(b"payload"), check_cancelled=True)
