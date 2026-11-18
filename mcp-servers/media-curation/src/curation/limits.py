"""The bounds of the two servers this one calls, restated so the runtime imports neither.

tests/contract/test_upstream_limits.py holds every value here to the constant it mirrors, so a change
on either server fails that test instead of a job.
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

PROBE_TIMEOUT_S = 30
SAMPLE_FRAMES_TIMEOUT_S = 300
DETECT_OBJECTS_TIMEOUT_S = 120
CAPTION_IMAGE_TIMEOUT_S = 300
EXTRACT_AUDIO_TIMEOUT_S = 300
TRANSCRIBE_AUDIO_TIMEOUT_S = 120

# video-curation-search
MAX_BUNDLES_PER_CALL = 30
MAX_BUNDLE_BYTES = 128 * 1024
MAX_JOB_ID_LENGTH = 256
CLASSIFICATIONS = ("public", "internal", "confidential", "restricted")
