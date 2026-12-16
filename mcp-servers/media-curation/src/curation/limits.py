# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The bounds of the two servers this one calls, restated so the runtime imports neither, and the
floors curation puts on a plan itself.

tests/contract/test_upstream_limits.py holds every value restated from a server to the constant it
mirrors, so a change on either server fails that test instead of a job.
"""

# media-processing
MAX_SAMPLED_FRAMES = 128
MAX_DETECT_IMAGES_PER_REQUEST = 32
MAX_CAPTION_IMAGES_PER_REQUEST = 64
MAX_AUDIO_PIECES_PER_RESULT = 256
MIN_PIECE_DURATION_NS = 1_000_000_000
MAX_PIECE_DURATION_NS = 900_000_000_000
MAX_IDEMPOTENCY_KEY_LENGTH = 256
MAX_SOURCE_DURATION_NS = 15 * 60 * 1_000_000_000
MODEL_PROFILE_NAME_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,63}$"
# caption_image and transcribe_audio are sent no deadline: media-processing computes each call's from
# the chosen model's measured speed, and refuses outright one a fixed deadline is too short for. These
# are the longest it can compute, so curation waits that long for an answer.
CAPTION_IMAGE_MAX_DEADLINE_S = 3600
TRANSCRIBE_AUDIO_MAX_DEADLINE_S = 3600

# curation's own: floors that bound what one accepted plan can ask for (threat model AV8). Faster
# than 30 fps is no more footage, and over the longest source this admits at most 27,000 frames and
# 900 keyframe windows; each window is a job unit, a database row and at least one upstream call.
MIN_FRAME_INTERVAL_NS = 33_333_334
MIN_KEYFRAME_WINDOW_NS = 1_000_000_000
# How far short of the requested range extracted speech may end before the job says so. An AAC track
# ordinarily ends a frame or so (about 21 ms) before the container's declared duration; anything past
# this is speech the index does not hold.
SPEECH_SHORTFALL_WARNING_NS = 1_000_000_000

PROBE_TIMEOUT_S = 30
SAMPLE_FRAMES_TIMEOUT_S = 300
DETECT_OBJECTS_TIMEOUT_S = 120
EXTRACT_AUDIO_TIMEOUT_S = 300

# video-curation-search
MAX_BUNDLES_PER_CALL = 30
MAX_BUNDLE_BYTES = 128 * 1024
MAX_JOB_ID_LENGTH = 256
MAX_MODEL_ID_LENGTH = 256
CLASSIFICATIONS = ("public", "internal", "confidential", "restricted")
# How index_chunk's refusal of a model_id other than the tenant's embedding model begins.
EMBEDDING_MODEL_MISMATCH = "embedding_model_mismatch"
