# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Footage, frames and audio stay out of Git unless they are a described test fixture.

Demo and evaluation footage shows real people who never agreed to be in this repository, and its
licence covers copyright only. Discipline alone kept it out until now: an NBA reel sat untracked and
unignored at the server root, one `git add .` away from a commit. These checks make the mistake loud.

`tests/media/` is the one place pixels belong. Every file there is generated from a recorded pipeline
and described by a sidecar that `test_media_fixtures.py` holds to its checksum.
"""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[2]
FIXTURES = "tests/media/"

# Container, elementary-stream, still-frame and audio suffixes. `.ts` is MPEG transport stream, the
# segment format HLS output writes; nothing in this repository is TypeScript. Vector images such as a
# `favicon.svg` are drawings, not captured media, so they are absent.
MEDIA_SUFFIXES = frozenset(
    {
        ".mp4",
        ".m4v",
        ".mkv",
        ".mov",
        ".webm",
        ".avi",
        ".flv",
        ".wmv",
        ".mpg",
        ".mpeg",
        ".ts",
        ".m2ts",
        ".mts",
        ".h264",
        ".h265",
        ".hevc",
        ".ivf",
        ".y4m",
        ".yuv",
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
        ".gif",
        ".tif",
        ".tiff",
        ".wav",
        ".mp3",
        ".m4a",
        ".aac",
        ".flac",
        ".ogg",
        ".opus",
    }
)

# Where footage and frames land by accident: the server root, a web directory, a frame dump.
ACCIDENTAL_MEDIA = (
    "132fccbc-7373-4b30-aa75-9a651419701f_1280x720.mp4",
    "game.mkv",
    "web/static/clip.webm",
    "frames/000123.jpg",
    "crops/player-24.png",
    "segments/seg-0001.ts",
    "audio/commentary.wav",
)


def _git(*arguments: str, cwd: Path) -> list[str]:
    completed = subprocess.run(["git", *arguments, "-z"], cwd=cwd, capture_output=True, check=True, text=True)
    return [entry for entry in completed.stdout.split("\0") if entry]


def _is_media(path: str) -> bool:
    return Path(path).suffix.lower() in MEDIA_SUFFIXES


def _ignored(paths: list[str]) -> set[str]:
    """The subset Git's ignore rules match, whether or not the files exist or are tracked."""
    completed = subprocess.run(
        ["git", "check-ignore", "--no-index", "--stdin", "-z"],
        cwd=ROOT,
        input="\0".join(paths) + "\0",
        capture_output=True,
        check=False,  # the exit status is asserted below
        text=True,
    )
    # Exit 1 means nothing matched, which is an answer; anything above it is a broken invocation.
    assert completed.returncode in (0, 1), completed.stderr
    return {entry for entry in completed.stdout.split("\0") if entry}


def _undescribed_media(tracked: list[str], root: Path) -> list[str]:
    """Tracked media outside `tests/media/` that no sidecar descriptor names by checksum.

    The sidecar is the `tests/media/` convention: `<stem>.json` beside the file, with its `file` and
    `sha256`. A file that has one has been admitted on purpose; a file without one was committed by
    accident.
    """
    undescribed = []
    for path in tracked:
        if not _is_media(path) or path.startswith(FIXTURES):
            continue
        media = root / path
        descriptor = media.with_suffix(".json")
        if descriptor.is_file():
            described = json.loads(descriptor.read_text(encoding="utf-8"))
            if (
                described.get("file") == media.name
                and described.get("sha256") == hashlib.sha256(media.read_bytes()).hexdigest()
            ):
                continue
        undescribed.append(path)
    return undescribed


def test_untracked_media_in_the_working_tree_is_ignored() -> None:
    # Read through the committed `.gitignore` files only. A clone's own `info/exclude` is local to
    # one machine, so a file it hides is still one `git add` away from a commit everywhere else.
    untracked = _git("ls-files", "--others", "--exclude-per-directory=.gitignore", cwd=ROOT)
    exposed = [path for path in untracked if _is_media(path) and not path.startswith(FIXTURES)]
    assert exposed == [], f"untracked media that `git add` would pick up: {exposed}"

    # Every suffix the guard calls media, in both cases, because camera files arrive as `.MP4`.
    every_suffix = [f"stray{suffix}" for suffix in MEDIA_SUFFIXES]
    every_suffix += [f"STRAY{suffix.upper()}" for suffix in MEDIA_SUFFIXES]
    candidates = [*ACCIDENTAL_MEDIA, *every_suffix]
    assert sorted(set(candidates) - _ignored(candidates)) == []


def test_a_new_fixture_under_tests_media_is_not_ignored() -> None:
    assert _ignored([f"{FIXTURES}h264-new-fixture-1s.mp4", f"{FIXTURES}digits-1f.png"]) == set()


def test_no_tracked_media_outside_tests_media_without_a_manifest() -> None:
    tracked = _git("ls-files", "--cached", cwd=ROOT)
    # The committed fixtures prove this listing is the one that holds media at all, so an empty or
    # misdirected listing fails here rather than passing the check below vacuously.
    assert any(path.startswith(FIXTURES) and _is_media(path) for path in tracked)

    assert _undescribed_media(tracked, ROOT) == []


def test_the_manifest_check_flags_a_committed_reel_and_accepts_a_described_one(
    tmp_path: Path,
) -> None:
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    (tmp_path / "reel.mp4").write_bytes(b"not really a reel")
    described = tmp_path / "docs" / "diagram.png"
    described.parent.mkdir()
    described.write_bytes(b"not really a diagram")
    (tmp_path / "docs" / "diagram.json").write_text(
        json.dumps({"file": "diagram.png", "sha256": hashlib.sha256(described.read_bytes()).hexdigest()}),
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "--force", "."], cwd=tmp_path, check=True)

    tracked = _git("ls-files", "--cached", cwd=tmp_path)

    assert _undescribed_media(tracked, tmp_path) == ["reel.mp4"]
