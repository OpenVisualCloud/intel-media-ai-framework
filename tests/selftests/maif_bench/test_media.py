# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""maif_bench.media offline: the lock, resumable download, mirror, fresh cut, subtitles, duration, staging."""

from __future__ import annotations

import hashlib
import subprocess
import threading
import zipfile
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast

import pytest

from maif_bench import media
from maif_tests.clients import McpClient, ToolCall

DATA = bytes(range(256)) * 400
SRT = (
    "1\n00:00:59,500 --> 00:01:01,000\nBefore and into the clip.\n\n2\n00:02:00,000 --> 00:02:01,250\nInside.\n\n"
    "3\n00:02:31,000 --> 00:02:32,000\nAfter the clip.\n"
)


def pin(data: bytes = DATA, url: str = "", name: str = "clip.mp4", meta: dict | None = None) -> media.MediaPin:
    return media.MediaPin(name, url, hashlib.sha256(data).hexdigest(), len(data), 1.0, meta or {})


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(media.MIRROR_ENV, raising=False)
    monkeypatch.setenv(media.CACHE_ENV, str(tmp_path / "default-cache"))


@pytest.fixture(name="server")
def _server() -> Iterator[dict]:
    state: dict = {"data": DATA, "ranges": True, "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802  # pylint: disable=invalid-name
            header = self.headers.get("Range")
            state["requests"].append(header)
            honoured = bool(header and state["ranges"])
            body = (
                state["data"][int((header or "").removeprefix("bytes=").rstrip("-")) :] if honoured else state["data"]
            )
            self.send_response(206 if honoured else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # pylint: disable=redefined-builtin
            del format, args

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield state
    httpd.shutdown()
    httpd.server_close()


def test_the_lock_pins_the_clip_its_sources_and_the_frames() -> None:
    lock = media.load_lock()
    frames = {f"caption-frames/f{i:02d}.jpg" for i in range(1, 31)}
    assert set(lock) == {"tos-90s.mp4", "ToS-4k-1920.mov.zip", "TOS-en.srt", "tos-90s.srt"} | frames
    assert lock["tos-90s.mp4"].duration_s == 90.125 and not lock["tos-90s.mp4"].url
    assert all(len(p.sha256) == 64 and p.size_bytes > 0 for p in lock.values())
    assert all(p.url.startswith("https://") for n, p in lock.items() if n in ("ToS-4k-1920.mov.zip", "TOS-en.srt"))
    assert media.clip_sha256() == lock["tos-90s.mp4"].sha256
    assert media.cache_dir().name == "default-cache" and media.mirror() is None


def test_a_partial_download_resumes_and_a_bad_digest_leaves_nothing(tmp_path: Path, server: dict) -> None:
    (tmp_path / "clip.mp4.part").write_bytes(DATA[:1000])
    path = media.fetch(pin(url=server["url"] + "/clip.mp4"), tmp_path, mirror_url="")
    assert path.read_bytes() == DATA and server["requests"] == ["bytes=1000-"]
    assert media.fetch(pin(url="http://127.0.0.1:9/never"), tmp_path, mirror_url="") == path  # cached: no request
    server["data"] = DATA[:-1] + b"x"
    with pytest.raises(media.MediaError, match="not the pinned one.*MAIF_BENCH_MEDIA"):
        media.fetch(pin(url=server["url"] + "/clip.mp4"), tmp_path / "bad", mirror_url="")
    assert not list((tmp_path / "bad").iterdir())


def test_a_mirror_url_that_ignores_range_and_a_mirror_directory(
    tmp_path: Path, server: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    server["ranges"] = False
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "clip.mp4.part").write_bytes(b"stale bytes")
    assert media.fetch(pin(), tmp_path / "a", mirror_url=server["url"]).read_bytes() == DATA
    with pytest.raises(media.MediaError, match="no public URL"):
        media.fetch(pin(), tmp_path / "b")
    (tmp_path / "mirror").mkdir()
    (tmp_path / "mirror" / "clip.mp4").write_bytes(DATA)
    monkeypatch.setenv(media.MIRROR_ENV, str(tmp_path / "mirror"))
    assert media.mirror() == str(tmp_path / "mirror")
    assert media.fetch(pin(), tmp_path / "b").read_bytes() == DATA


def test_the_subtitles_are_sliced_to_the_clip_and_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sliced = media.slice_srt(SRT, 60.0, 150.0)
    assert (
        sliced
        == "1\n00:00:00,000 --> 00:00:01,000\nBefore and into the clip.\n\n2\n00:01:00,000 --> 00:01:01,250\nInside.\n"
    )
    (tmp_path / "mirror").mkdir()
    (tmp_path / "mirror" / "TOS-en.srt").write_text(SRT)
    lock = {"TOS-en.srt": pin(SRT.encode(), name="TOS-en.srt"), "tos-90s.srt": pin(sliced.encode(), name="tos-90s.srt")}
    monkeypatch.setattr(media, "load_lock", lambda path=None: lock)
    assert media.subtitles(tmp_path / "cache", str(tmp_path / "mirror")) == sliced
    lock["tos-90s.srt"] = media.MediaPin("tos-90s.srt", "", "0" * 64, 1, 0.0)
    with pytest.raises(media.MediaError, match="slice"):
        media.subtitles(tmp_path / "cache", str(tmp_path / "mirror"))


class Film:
    """A tiny synthetic film in a zip in a mirror directory, and the lock pinning its cut."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.ffmpeg = media._ffmpeg()  # noqa: SLF001
        self.mirror = root / "mirror"
        self.mirror.mkdir()
        movie, ref = root / "film.mov", root / "ref.mp4"
        base = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin"]
        subprocess.run(
            [*base, "-f", "lavfi", "-i", "testsrc=duration=6:size=96x64:rate=10", "-f", "lavfi", "-i",
             "sine=duration=6", "-c:v", "libx264", "-g", "10", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
             "-y", str(movie)], check=True)  # fmt: skip  # noqa: S603
        subprocess.run([*base, "-ss", "2", "-i", str(movie), "-t", "3", "-c", "copy", "-movflags", "+faststart",
                        "-y", str(ref)], check=True)  # fmt: skip  # noqa: S603
        with zipfile.ZipFile(self.mirror / "film.zip", "w") as bundle:
            bundle.write(movie, "film.mov")
        for name, value in (("CLIP_FILM_SPAN_S", (2.0, 5.0)), ("CLIP", "clip.mp4"), ("ZIP", "film.zip")):
            monkeypatch.setattr(media, name, value)
        monkeypatch.setattr(media, "frame_times", lambda: {"f01": 1.0, "f02": 2.5})
        zipped = self.mirror / "film.zip"
        self.lock = {
            "film.zip": media.MediaPin("film.zip", "", media.sha256_file(zipped), zipped.stat().st_size, 0.0,
                                       {"member": "film.mov", "member_sha256": media.sha256_file(movie)}),
            "clip.mp4": media.MediaPin("clip.mp4", "", media.sha256_file(ref), ref.stat().st_size, 3.0,
                                       media.clip_hashes(self.ffmpeg, ref)),
        }  # fmt: skip
        for frame, t_s in media.frame_times().items():
            name = f"caption-frames/{frame}.jpg"
            md5 = media.frame_md5(self.ffmpeg, movie, media.CLIP_FILM_SPAN_S[0] + t_s + media.FRAME_OFFSET_S)
            self.lock[name] = media.MediaPin(name, "", "0" * 64, 1, 0.0, {"frame_md5": md5})
        monkeypatch.setattr(media, "load_lock", lambda path=None: self.lock)


@pytest.fixture(name="film")
def _film(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Film:
    return Film(tmp_path, monkeypatch)


def test_a_fresh_cut_is_verified_by_decoded_hashes_and_staged(tmp_path: Path, film: Film) -> None:
    cache = tmp_path / "cache"
    got = media.clip(cache, str(film.mirror))
    assert got.duration_s == pytest.approx(3.0, abs=1.0) and got.sha256 == film.lock["clip.mp4"].sha256
    assert media.clip_hashes(film.ffmpeg, got.path) == dict(film.lock["clip.mp4"].meta)
    frames = media.caption_frames(cache, str(film.mirror))
    assert sorted(frames) == ["f01", "f02"] and all(p.read_bytes()[:2] == b"\xff\xd8" for p in frames.values())
    assert not [p for p in cache.iterdir() if p.name.startswith(".cut-")] and not (cache / "film.mov").exists()
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    listing = {"honest": True}

    class Mp:
        def call(self, tool: str, arguments: dict) -> ToolCall:
            assert (tool, arguments) == ("list_workspace_inputs", {})
            sha = media.sha256_file(next(inputs.glob("maif-bench-*"))) if listing["honest"] else "0" * 64
            uri = f"workspace://inputs/{media.STAGED_PREFIX}{got.name}"
            return ToolCall(tool, {"data": {"sources": [{"uri": uri, "expected_sha256": sha}]}}, False, "")

    staged = media.stage(inputs, got, cast(McpClient, Mp()))
    assert staged.name == f"maif-bench-{got.name}" and staged.uri == f"workspace://inputs/{staged.name}"
    assert staged.sha256 == got.sha256 and staged.duration_s == got.duration_s
    assert staged.path.stat().st_mode & 0o777 == 0o644 and [p.name for p in inputs.iterdir()] == [staged.name]
    media.remove(staged)
    listing["honest"] = False
    with pytest.raises(media.MediaError, match="lists workspace://inputs/maif-bench-"):
        media.stage(inputs, got, cast(McpClient, Mp()))
    assert not list(inputs.iterdir())


def test_a_cut_with_other_decoded_content_is_refused_and_leaves_nothing(tmp_path: Path, film: Film) -> None:
    old = film.lock["clip.mp4"]
    film.lock["clip.mp4"] = media.MediaPin(
        old.name, "", old.sha256, old.size_bytes, 3.0, {**old.meta, "audio_md5": "0"}
    )
    with pytest.raises(media.MediaError, match="decoded content"):
        media.fetch(film.lock["clip.mp4"], tmp_path / "cache", str(film.mirror))
    assert not (tmp_path / "cache" / "clip.mp4").exists()
    assert not [p for p in (tmp_path / "cache").iterdir() if p.name.startswith(".cut-")]


def test_a_verified_cut_with_other_bytes_is_accepted_but_a_stray_file_is_not(tmp_path: Path, film: Film) -> None:
    old = film.lock["clip.mp4"]
    other = media.MediaPin(old.name, "", hashlib.sha256(b"x").hexdigest(), old.size_bytes, 3.0, old.meta)
    path = media.fetch(other, tmp_path / "cache", str(film.mirror))
    assert media.lock_identity(other, path) == media.sha256_file(path) != other.sha256
    assert media.fetch(other, tmp_path / "cache", "") == path  # accepted again, not re-cut
    stray = tmp_path / "stray.mp4"
    stray.write_bytes(b"not the clip")
    assert media.lock_identity(old, stray) == old.sha256
