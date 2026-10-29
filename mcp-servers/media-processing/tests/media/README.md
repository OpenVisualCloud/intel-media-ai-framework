# Test Media

Fixtures in this directory are generated explicitly in the pinned DL Streamer image and
consumed offline by integration tests. Their manifests record the generator pipeline,
runtime versions, checksum, and expected stream properties.

`h264-bframes-4s.mp4` is made with the image's ffmpeg rather than a GStreamer graph, so its manifest
records `generator.command` in place of `generator.pipeline`. It exists because the image's own H.264
encoder writes no B-frames, and its manifest records the timestamps a key-unit seek gets wrong in such
an encode.

`h264-drawn-digits-2f.mp4` is drawn by `generate_drawn_digits.py`, beside it, which runs in the pinned
image. Its manifest records the command, where each drawn item sits, and what the committed recognition
profile reads there.
