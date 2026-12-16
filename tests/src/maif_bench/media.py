# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The bench media: fetched on first use (HTTP Range resume), pinned by sha256 in media.lock, staged where
media-processing reads it, and probed (duration).

Sources, in order: the cache directory, the mirror (``MAIF_BENCH_MEDIA``: a directory or an http(s) base URL), then
the pin's own URL. The clip and the 30 caption frames have no public URL: when the cache and the mirror lack them
they are cut with imageio-ffmpeg from the official zip (film seconds 60-150; frames at 60 + t_s - 0.7917 s) and
checked by decoded hashes (media.lock ``meta``), because another ffmpeg writes other container bytes for the same
pictures. A verified cut gets a sidecar ``<name>.cut`` holding its own sha256, which ``fetch`` accepts.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess  # nosec B404 - runs the bundled ffmpeg with fixed arguments
import tempfile
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

import httpx
import yaml

from maif_bench.quality import Cue, load_gold, parse_srt
from maif_tests.clients import McpClient
from maif_tests.media import INPUT_URI, listed_inputs, sha256_file

LOCK_PATH = Path(__file__).with_name("media.lock")
CACHE_ENV = "MAIF_BENCH_CACHE"
MIRROR_ENV = "MAIF_BENCH_MEDIA"
STAGED_PREFIX = "maif-bench-"  # not maif-test-: the harness's sweep of its own inputs must never delete the clip
CLIP = "tos-90s.mp4"
ZIP = "ToS-4k-1920.mov.zip"
SUBTITLES = "TOS-en.srt"  # the film's published subtitles, sliced to the clip by subtitles()
FRAMES_PREFIX = "caption-frames/"
CLIP_FILM_SPAN_S = (60.0, 150.0)  # the clip is these film seconds (its WER reference is the subtitles of that span)
FRAME_WIDTH = 1280
FRAME_OFFSET_S = -0.7917  # the frame really shown is this much before the checklist's t_s
SIDECAR = ".cut"
_TIMEOUT_S = 600.0
_CHUNK = 1 << 20
_FRAMEMD5 = re.compile(r"^\d+,\s*-?\d+,\s*-?\d+,\s*\d+,\s*\d+,\s*([0-9a-f]{32})\s*$")


class MediaError(RuntimeError):
    """The media cannot be had as pinned; the message names the fix."""


@dataclass(frozen=True)
class MediaPin:
    """One media.lock entry."""

    name: str
    url: str
    sha256: str
    size_bytes: int
    duration_s: float
    meta: Mapping[str, str] = field(default_factory=dict)  # decoded hashes of a cut, the zip's member


def load_lock(path: Path = LOCK_PATH) -> Mapping[str, MediaPin]:
    data = cast(dict[str, dict[str, Any]], yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    return {
        name: MediaPin(
            name=name,
            url=str(entry.get("url") or ""),
            sha256=str(entry["sha256"]),
            size_bytes=int(entry["size_bytes"]),
            duration_s=float(entry.get("duration_s") or 0.0),
            meta={str(k): str(v) for k, v in (entry.get("meta") or {}).items()},
        )
        for name, entry in data.items()
    }


def cache_dir() -> Path:
    return Path(os.environ.get(CACHE_ENV) or Path.home() / ".cache/maif-bench/media")


def mirror() -> str | None:
    return os.environ.get(MIRROR_ENV) or None


def _matches(path: Path, pin: MediaPin) -> bool:
    return path.is_file() and path.stat().st_size == pin.size_bytes and sha256_file(path) == pin.sha256


def _error(pin: MediaPin, reason: str) -> MediaError:
    return MediaError(
        f"media {pin.name}: {reason}; fix: put {pin.name} (sha256 {pin.sha256}, {pin.size_bytes} bytes) in "
        f"{cache_dir()}, or set {MIRROR_ENV} to a directory or URL that holds it"
    )


def download(url: str, part: Path, size_bytes: int, proxy: str | None = None) -> None:
    """Fetch ``url`` into ``part``, resuming from its current size with an HTTP Range request."""
    have = part.stat().st_size if part.exists() else 0
    if have >= size_bytes > 0:
        return
    headers = {"Range": f"bytes={have}-"} if have else {}
    with httpx.Client(trust_env=False, proxy=proxy, timeout=httpx.Timeout(60.0, read=300.0)) as client:
        with client.stream("GET", url, headers=headers, follow_redirects=True) as response:
            response.raise_for_status()
            mode = "ab" if response.status_code == 206 else "wb"  # 200: the server ignored Range
            with part.open(mode) as out:
                for chunk in response.iter_bytes(_CHUNK):
                    out.write(chunk)


def _proxy(url: str) -> str | None:
    """Only the proxy is taken from the environment (for the one internet fetch), never for loopback."""
    if urlsplit(url).hostname in ("127.0.0.1", "localhost", "::1"):
        return None
    return next((os.environ[k] for k in ("HTTPS_PROXY", "https_proxy") if os.environ.get(k)), None)


def _cuttable(pin: MediaPin) -> bool:
    return "video_frames" in pin.meta or "frame_md5" in pin.meta  # the clip and the frames; not the zip


def lock_identity(pin: MediaPin, path: Path) -> str:
    """The sha256 that stands for the lock for ``path``: the pin's, or (for a fresh cut that is decoded-equal but
    byte-different, e.g. another ffmpeg) the file's own, which the decoded hashes vouch for."""
    return sha256_file(path) if path.is_file() and not _matches(path, pin) and _verified(path) else pin.sha256


def _from_source(pin: MediaPin, part: Path, mirror_url: str | None) -> bool:
    """Copy or download the pin into ``part``; False when no source holds it (a fresh cut may follow)."""
    mirror_url = mirror_url if mirror_url is not None else mirror()
    if mirror_url and not mirror_url.startswith(("http://", "https://")):
        source = Path(mirror_url) / pin.name
        if not source.is_file():
            if _cuttable(pin):
                return False
            raise _error(pin, f"not in the cache and not in the mirror directory {mirror_url}")
        shutil.copyfile(source, part)
        return True
    url = f"{mirror_url.rstrip('/')}/{pin.name}" if mirror_url else pin.url
    if not url:
        if _cuttable(pin):
            return False
        raise _error(pin, "not in the cache, no mirror set, and it has no public URL")
    try:
        download(url, part, pin.size_bytes, _proxy(url))
    except httpx.HTTPError as error:
        raise _error(pin, f"download from {url} failed: {type(error).__name__}") from error
    return True


def _zip(cache: Path, mirror_url: str | None) -> Path:
    pin = load_lock()[ZIP]
    try:
        return fetch(pin, cache, mirror_url)
    except MediaError:  # a mirror without the zip: the official URL
        return fetch(pin, cache, "")


def fetch(pin: MediaPin, cache: Path, mirror_url: str | None = None) -> Path:
    """The cached file, downloaded (resuming with Range) when missing; raises on a sha256 mismatch.

    The clip and the caption frames (their ``meta`` holds decoded hashes) are accepted by byte sha256 (cache,
    mirror) or as a verified fresh cut from the official zip, never unchecked."""
    target = cache / pin.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if _matches(target, pin) or (_cuttable(pin) and _verified(target)):
        return target
    part = target.with_name(target.name + ".part")
    if not _from_source(pin, part, mirror_url):
        _cut_media(cache, load_lock(), lambda: _zip(cache, mirror_url))
        return target
    if not _matches(part, pin):
        found = sha256_file(part) if part.exists() else "nothing"
        part.unlink(missing_ok=True)
        raise _error(pin, f"the fetched file has sha256 {found}, not the pinned one")
    part.replace(target)
    return target


# ------------------------------------------------------------------------------------------------ the fresh cut


def _ffmpeg() -> str:
    """The static ffmpeg of the ``imageio-ffmpeg`` dependency (no system ffmpeg is assumed)."""
    try:
        import imageio_ffmpeg  # pylint: disable=import-outside-toplevel  # only a fresh cut needs it

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except (ImportError, RuntimeError) as error:
        raise MediaError(
            f"imageio-ffmpeg has no ffmpeg for this platform ({type(error).__name__}); fix: put the pinned clip "
            f"and frames in {cache_dir()}, or set {MIRROR_ENV}"
        ) from error


def _run(ffmpeg: str, args: list[str]) -> str:
    done = subprocess.run(  # nosec B603 - fixed argv, no shell
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", *args],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
        check=False,
    )
    if done.returncode:
        raise MediaError(f"ffmpeg exited {done.returncode}: {done.stderr.strip()[-200:]}; fix: rerun")
    return done.stdout


def clip_hashes(ffmpeg: str, path: Path) -> dict[str, str]:
    """The decoded identity of a clip: frame count, sha256 of the per-frame md5s, md5 of the decoded audio."""
    lines = _run(ffmpeg, ["-i", str(path), "-map", "0:v:0", "-f", "framemd5", "-"]).splitlines()
    digests = [m[1] for line in lines if (m := _FRAMEMD5.match(line))]
    audio = _run(ffmpeg, ["-i", str(path), "-map", "0:a:0", "-f", "md5", "-"]).strip().removeprefix("MD5=")
    return {
        "video_frames": str(len(digests)),
        "video_frames_sha256": hashlib.sha256("".join(digests).encode()).hexdigest(),
        "audio_md5": audio,
    }


def frame_md5(ffmpeg: str, movie: Path, at_s: float) -> str:
    """md5 of the raw decoded film picture at ``at_s`` (accurate seek): what the JPEG is made from."""
    return _run(ffmpeg, ["-ss", f"{at_s:.4f}", "-i", str(movie), "-frames:v", "1", "-f", "md5", "-"]).strip()[4:]


def frame_times() -> dict[str, float]:
    return dict(load_gold().frame_t_s)


def _verified(path: Path) -> bool:
    side = path.with_name(path.name + SIDECAR)
    return path.is_file() and side.is_file() and side.read_text(encoding="ascii") == sha256_file(path)


def _movie(zip_pin: MediaPin, archive: Path, scratch: Path) -> Path:
    member = zip_pin.meta["member"]
    movie = scratch / member
    with zipfile.ZipFile(archive) as bundle, bundle.open(member) as source, movie.open("wb") as out:
        shutil.copyfileobj(source, out, _CHUNK)
    if sha256_file(movie) != zip_pin.meta["member_sha256"]:
        raise _error(zip_pin, f"its member {member} differs from the pinned one (delete the cached zip)")
    return movie


def _cut_media(cache: Path, lock: Mapping[str, MediaPin], zip_path: Callable[[], Path]) -> None:
    """Cut the clip and every caption frame into ``cache`` from the official zip (``zip_path()`` fetches it),
    verified by decoded hashes against the ``meta`` of the lock's pins (MediaError on a difference, nothing left
    behind)."""
    ffmpeg = _ffmpeg()
    start, end = CLIP_FILM_SPAN_S
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache, prefix=".cut-") as tmp:
        scratch = Path(tmp)
        movie = _movie(lock[ZIP], zip_path(), scratch)
        cut = scratch / CLIP
        _run(ffmpeg, ["-ss", f"{start:g}", "-i", str(movie), "-t", f"{end - start:g}", "-c", "copy",
                      "-movflags", "+faststart", "-y", str(cut)])  # fmt: skip
        if (found := clip_hashes(ffmpeg, cut)) != {k: lock[CLIP].meta[k] for k in found}:
            raise _error(lock[CLIP], f"the cut's decoded content {found} differs from the pinned one")
        outputs = {CLIP: cut}
        for frame, t_s in frame_times().items():
            name, at = f"{FRAMES_PREFIX}{frame}.jpg", start + t_s + FRAME_OFFSET_S
            if frame_md5(ffmpeg, movie, at) != lock[name].meta["frame_md5"]:
                raise _error(lock[name], f"the film picture at {at:.4f} s differs from the pinned one")
            jpeg = scratch / f"{frame}.jpg"
            _run(ffmpeg, ["-ss", f"{at:.4f}", "-i", str(movie), "-frames:v", "1",
                          "-vf", f"scale={FRAME_WIDTH}:-1", "-q:v", "2", "-y", str(jpeg)])  # fmt: skip
            outputs[name] = jpeg
        movie.unlink()
        for name, path in outputs.items():
            target = cache / name
            target.parent.mkdir(parents=True, exist_ok=True)
            path.replace(target)
            target.with_name(target.name + SIDECAR).write_text(sha256_file(target), encoding="ascii")


# ------------------------------------------------------------------------------------------------ the public API


@dataclass(frozen=True)
class Clip:
    name: str
    path: Path
    sha256: str  # the lock's, or a verified cut's own (lock_identity)
    duration_s: float


def clip(cache: Path | None = None, mirror_url: str | None = None) -> Clip:
    """The bench clip: cache, mirror, or a fresh ffmpeg cut checked by decoded hashes."""
    pin = load_lock()[CLIP]
    path = fetch(pin, cache or cache_dir(), mirror_url)
    return Clip(pin.name, path, lock_identity(pin, path), pin.duration_s)  # the lock pins the duration


def clip_sha256() -> str:
    """The clip's pinned sha256, without fetching it."""
    return load_lock()[CLIP].sha256


def caption_frames(cache: Path | None = None, mirror_url: str | None = None) -> dict[str, Path]:
    """Frame id (f01...) -> the pinned caption-checklist JPEG, fetched like the clip."""
    pins = [pin for name, pin in sorted(load_lock().items()) if name.startswith(FRAMES_PREFIX)]
    return {Path(pin.name).stem: fetch(pin, cache or cache_dir(), mirror_url) for pin in pins}


def _srt_time(seconds: float) -> str:
    total = round(seconds * 1000)
    hours, rest = divmod(total, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    return f"{hours:02d}:{minutes:02d}:{rest // 1000:02d},{rest % 1000:03d}"


def slice_srt(text: str, start_s: float, end_s: float) -> str:
    """The SubRip cues overlapping [start_s, end_s], clipped to it, shifted so start_s is 0, renumbered."""
    kept = [cue for cue in parse_srt(text) if cue.end_s > start_s and cue.start_s < end_s]

    def span(c: Cue) -> str:
        return f"{_srt_time(max(c.start_s, start_s) - start_s)} --> {_srt_time(min(c.end_s, end_s) - start_s)}"

    return "\n".join(f"{n}\n{span(c)}\n{c.text}\n" for n, c in enumerate(kept, 1))


def subtitles(cache: Path | None = None, mirror_url: str | None = None) -> str:
    """The clip's SubRip text (the WER reference): the film's published subtitles sliced to the clip's span,
    checked against the pinned digest of that slice."""
    lock = load_lock()
    source = fetch(lock[SUBTITLES], cache or cache_dir(), mirror_url)
    text = slice_srt(source.read_text(encoding="utf-8"), *CLIP_FILM_SPAN_S)
    pin = lock["tos-90s.srt"]
    if hashlib.sha256(text.encode()).hexdigest() != pin.sha256:
        raise _error(pin, f"the slice of {SUBTITLES} differs from the pinned one")
    return text


@dataclass(frozen=True)
class Staged:
    """The clip copied into media-processing's workspace under a ``maif-bench-`` name."""

    clip: Clip
    path: Path

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def uri(self) -> str:
        return f"{INPUT_URI}{self.path.name}"

    @property
    def sha256(self) -> str:
        return self.clip.sha256

    @property
    def duration_s(self) -> float:
        return self.clip.duration_s


def stage(inputs_dir: Path, clip: Clip, mp: McpClient) -> Staged:  # pylint: disable=redefined-outer-name
    """Copy ``clip`` into the workspace ``inputs_dir`` and check media-processing lists it with its digest."""
    target = inputs_dir / f"{STAGED_PREFIX}{clip.name}"
    part = inputs_dir / f".{target.name}.part"  # list_workspace_inputs skips dotfiles while the copy is partial
    shutil.copyfile(clip.path, part)
    part.chmod(0o644)
    part.replace(target)
    staged = Staged(clip, target)
    try:
        listed = listed_inputs(mp).sources.get(staged.uri)
    except AssertionError as error:
        listed = f"unavailable ({error})"
    if (listed or "").removeprefix("sha256:") != clip.sha256:
        remove(staged)
        raise MediaError(
            f"media-processing lists {staged.uri} with digest {listed!r}, want {clip.sha256}; fix: check that "
            f"{inputs_dir} is the host path mounted at /workspace/inputs (MAIF_WORKSPACE_DIR)"
        )
    return staged


def remove(staged: Staged) -> None:
    staged.path.unlink(missing_ok=True)
