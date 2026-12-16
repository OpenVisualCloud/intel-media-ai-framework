# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from media_mcp.contracts.frames import FrameSelectionMode
from media_mcp.pipelines.operation import MediaOperationCancelled, MediaOperationError


def sampling_targets(
    start_ns: int,
    end_ns: int,
    interval_ns: int,
    max_frames: int,
) -> tuple[int, ...]:
    targets = []
    target = start_ns
    while target < end_ns and len(targets) < max_frames:
        targets.append(target)
        target += interval_ns
    return tuple(targets)


@dataclass(frozen=True)
class FrameSelection:
    """Which frames one run will keep, decided before any pipeline exists.

    The whole mode dispatch lives in `frame_selection` below and lands here as data, so the service
    stages outputs and the adapter builds a graph without either one branching on a mode again.
    `targets_ns` is empty in `keyframe` mode, where no instant was ever requested.

    `truncated` is what the *selection* already knows: interval mode's targets are arithmetic, so a
    cut list is provable up front. Keyframe mode cannot know — the count belongs to the encode — so
    it reports false here and the run answers instead.
    """

    mode: FrameSelectionMode
    start_ns: int
    end_ns: int
    max_frames: int
    targets_ns: tuple[int, ...]
    truncated: bool
    #: How many artifact slots the run needs staged. A target count in interval mode, and the whole
    #: ceiling in keyframe mode, because how many access points a range holds is unknown until it
    #: has been read.
    output_count: int


def frame_selection(
    *,
    mode: FrameSelectionMode,
    start_ns: int,
    end_ns: int,
    interval_ns: int | None,
    max_frames: int,
) -> FrameSelection:
    """Reduce one request's selection fields to the plan a run executes.

    Pure, and the only place the two modes are told apart. The contract refuses a mode and interval
    that disagree; this refuses the same pairing again rather than inventing a default, because a
    selector reached with an interval it must not use has no honest answer to give.
    """
    if (mode == "interval") != (interval_ns is not None):
        raise ValueError(f"mode {mode!r} cannot be selected with interval_ns={interval_ns!r}")
    if interval_ns is None:
        return FrameSelection(
            mode=mode,
            start_ns=start_ns,
            end_ns=end_ns,
            max_frames=max_frames,
            targets_ns=(),
            truncated=False,
            output_count=max_frames,
        )
    targets_ns = sampling_targets(start_ns, end_ns, interval_ns, max_frames)
    return FrameSelection(
        mode=mode,
        start_ns=start_ns,
        end_ns=end_ns,
        max_frames=max_frames,
        targets_ns=targets_ns,
        truncated=start_ns + max_frames * interval_ns < end_ns,
        output_count=len(targets_ns),
    )


class FrameSamplingCancelled(MediaOperationCancelled):
    message = "Frame sampling was cancelled."


class FrameSamplingError(MediaOperationError):
    """Frame sampling's own coded failure, so the service can name exactly this operation."""


@dataclass(frozen=True)
class SampledFrameOutput:
    #: Null in `keyframe` mode: nothing was requested, so there is no requested instant to report.
    target_pts_ns: int | None
    source_pts_ns: int
    source_duration_ns: int
    width: int
    height: int
    output_index: int
    #: Whether the encoded buffer behind this image carried no delta-unit flag. Null when selection
    #: never looked, which is every frame in `interval` mode.
    is_access_point: bool | None = None


@dataclass(frozen=True)
class FrameSampling:
    frames: tuple[SampledFrameOutput, ...]
    decoded_frame_count: int
    bus_outcome: str
    pipeline_final_state: str
    gstreamer_version: str
    #: Whether the run saw more selectable frames than it was allowed to keep. Only a run can
    #: answer that in `keyframe` mode; interval mode's own answer comes from `FrameSelection`.
    truncated: bool = False


class FrameSampler(Protocol):
    async def sample(  # pylint: disable=too-many-arguments,too-many-positional-arguments  # the whole sampling request, one value each
        self,
        source_path: Path,
        output_paths: tuple[Path, ...],
        selection: FrameSelection,
        stream_index: int,
        output_width: int,
        output_height: int,
        timeout_seconds: float,
    ) -> FrameSampling: ...
