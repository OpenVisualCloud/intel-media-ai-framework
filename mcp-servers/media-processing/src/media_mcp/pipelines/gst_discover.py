from pathlib import Path

from anyio import to_thread

from media_mcp.pipelines.discover import (
    DiscoveredAudioStream,
    DiscoveredMedia,
    DiscoveredVideoStream,
    MediaDiscoveryError,
)
from media_mcp.pipelines.gst_support import initialize_gst


def reported_or_unknown(value: int) -> int | None:
    """A count, rate, or bitrate `GstPbutils` did not report, told as unknown rather than as zero.

    `GstPbutils` reports an absent channel count, sample rate, or bitrate as `0`, and a missing
    rate is not a rate: a caller that receives `0` cannot tell it from a real measurement, and
    downstream policy must refuse rather than assume. So an unreported value reaches the caller as
    null.

    Audio and video both need it. Measured in the pinned image, `get_bitrate()` reports a usable
    video bitrate for every committed fixture while `get_max_bitrate()` returns `0` for
    `h264-omz-crossroad-1f`, so the zero case is real on the video side too — and `clip_video`
    refuses a frame-exact clip rather than encoding at some invented default when it appears.
    """

    return value if value > 0 else None


class GstPbutilsMediaDiscoverer:
    async def discover(
        self, source_path: Path, timeout_seconds: float
    ) -> DiscoveredMedia:
        return await to_thread.run_sync(
            self._discover_sync,
            source_path,
            timeout_seconds,
            abandon_on_cancel=False,
        )

    @staticmethod
    def _discover_sync(source_path: Path, timeout_seconds: float) -> DiscoveredMedia:
        initialize_gst()
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstPbutils", "1.0")
        from gi.repository import GLib, Gst, GstPbutils

        try:
            discoverer = GstPbutils.Discoverer.new(
                max(1, int(timeout_seconds * Gst.SECOND))
            )
        except GLib.Error as error:
            # The media adapters report a pipeline they cannot build as `MEDIA_CORRUPT`, not
            # retryable; discovery follows them rather than letting a raw `GLib.Error` escape
            # the probe shell with no registered code.
            raise MediaDiscoveryError(
                "MEDIA_CORRUPT", "The media discoverer is unavailable."
            ) from error
        try:
            info = discoverer.discover_uri(Gst.filename_to_uri(str(source_path)))
        except GLib.Error as error:
            raise MediaDiscoveryError(
                "MEDIA_CORRUPT", "The media source is corrupt or unreadable."
            ) from error

        result = info.get_result()
        if result == GstPbutils.DiscovererResult.TIMEOUT:
            raise MediaDiscoveryError(
                "DEADLINE_EXCEEDED",
                "Media discovery exceeded its deadline.",
                retryable=True,
            )
        if result == GstPbutils.DiscovererResult.MISSING_PLUGINS:
            raise MediaDiscoveryError(
                "UNSUPPORTED_MEDIA", "The media requires an unavailable plugin."
            )
        if result != GstPbutils.DiscovererResult.OK:
            raise MediaDiscoveryError(
                "MEDIA_CORRUPT", "The media source is corrupt or unreadable."
            )

        root_stream = info.get_stream_info()
        container_caps = root_stream.get_caps() if root_stream is not None else None
        video_streams_list = []
        for index, stream in enumerate(info.get_video_streams()):
            frame_rate_numerator = stream.get_framerate_num()
            variable_frame_rate = frame_rate_numerator == 0
            par_numerator = stream.get_par_num()
            par_denominator = stream.get_par_denom()
            known_par = par_numerator > 0 and par_denominator > 0
            video_streams_list.append(
                DiscoveredVideoStream(
                    index=index,
                    codec=stream.get_caps().to_string(),
                    width=stream.get_width(),
                    height=stream.get_height(),
                    frame_rate_numerator=(
                        None if variable_frame_rate else frame_rate_numerator
                    ),
                    frame_rate_denominator=(
                        None
                        if variable_frame_rate
                        else stream.get_framerate_denom()
                    ),
                    pixel_aspect_ratio_numerator=(
                        par_numerator if known_par else None
                    ),
                    pixel_aspect_ratio_denominator=(
                        par_denominator if known_par else None
                    ),
                    variable_frame_rate=variable_frame_rate,
                    bitrate_bps=reported_or_unknown(stream.get_bitrate()),
                )
            )
        video_streams = tuple(video_streams_list)
        audio_streams = tuple(
            DiscoveredAudioStream(
                index=index,
                codec=stream.get_caps().to_string(),
                channels=reported_or_unknown(stream.get_channels()),
                sample_rate_hz=reported_or_unknown(stream.get_sample_rate()),
                bitrate_bps=reported_or_unknown(stream.get_bitrate()),
            )
            for index, stream in enumerate(info.get_audio_streams())
        )

        return DiscoveredMedia(
            container=container_caps.to_string() if container_caps is not None else None,
            duration_ns=int(info.get_duration()),
            seekable=info.get_seekable(),
            video_streams=video_streams,
            audio_streams=audio_streams,
        )