---
read this when: you are about to write your first request by hand, or a reply came back in a shape you did not expect and you want one known-good exchange to compare it against
owns: one end-to-end worked example of calling an implemented tool
defers to: docs/using/contract-semantics.md for the frozen semantics, docs/using/setup.md for how to run it
evidence: tests/protocol/test_probe_video.py and tests/integration/test_probe_video.py
---
# Your First Tool Call

This page shows one complete `probe_video` exchange — request, success envelope, failure
envelope — and points at the three contract rules the envelope exists to enforce. Read it after
[Try It Locally](setup.md), with [Tool Contract Semantics](contract-semantics.md) beside it.

`probe_video` is the smallest implemented tool: it opens a video, reports what is inside, and
changes nothing.

## What the Caller Must Already Have

There is no public tool for creating a workspace or uploading a file, and that is deliberate.
Before any media call can happen, a trusted component must have provisioned a workspace and placed the
source below its input root. In tests and in the local profile, `LocalExecutionContextProvider`
provisions it. Who does this in an integrated deployment is not settled, and until it is, a human typing
a filesystem path cannot invoke these tools —
[Transport](transport.md#two-constraints-a-client-cannot-work-around) records why that constraint is
kept.

The caller itself needs one thing, and gets it by asking: **call `list_workspace_inputs` first.** It
takes no arguments and returns each addressable source as exactly the object the `source` argument
below takes, `expected_sha256` included. Copy those two fields through. A digest you computed yourself
is a second opinion about the same bytes, and an invented one is refused.

## The Request

```json
{
  "source": {
    "uri": "workspace://inputs/h264-aac-2s.mp4",
    "expected_sha256": "c253369cc3f043781f8ca518ee31d38947139c4df850dd912540cb22914d6b49"
  },
  "execution": {
    "timeout_seconds": 10
  }
}
```

Four things are worth noticing, because each is a rule rather than a style choice:

- **There is no `workspace_id` here, and that is now the normal form.** One server serves one workspace
  and addresses it without being told. The field is still accepted, and a value that disagrees with the
  served workspace is refused with `SOURCE_UNAVAILABLE` — which is the point of passing it: it catches a
  client that outlived a restart onto a different workspace. When state does need naming, it is named by
  an explicit application handle in the payload rather than by a transport session, so a retry on a new
  connection still resolves.
- **`expected_sha256` is required, not optional.** The caller commits to exact bytes; the
  resolver verifies them and works from its own verified snapshot afterwards, so replacing the
  workspace file mid-operation cannot change what GStreamer reads.
- **There is no pipeline string, model URL, credential, or header field.** Callers cannot
  supply any of those, at any tool.
- **The deadline is the caller's, bounded by the profile.** `probe_video` caps it at 30 seconds.

**Stream indexes are per media type and zero-based.** `video_streams` and `audio_streams` are each
numbered from `0` independently, so a file with one video and one audio stream reports `index: 0`
twice rather than `0` and `1`. A `stream_index` a later tool accepts — `extract_audio`,
`sample_frames` — selects within that media type's own numbering, matching what `probe_video`
returned, and never a container-wide track position.

## The Success Envelope

```json
{
  "status": "ok",
  "operation_id": "WBb7INRIuvvhwsy-O8GyBcxO",
  "source": {
    "uri": "workspace://inputs/h264-aac-2s.mp4",
    "source_id": "sha256:c253369cc3f043781f8ca518ee31d38947139c4df850dd912540cb22914d6b49",
    "sha256": "c253369cc3f043781f8ca518ee31d38947139c4df850dd912540cb22914d6b49",
    "size_bytes": 161517
  },
  "data": {
    "container": "video/quicktime, variant=(string)iso",
    "duration_ns": 2021333333,
    "seekable": true,
    "has_audio": true,
    "video_streams": [
      {
        "index": 0,
        "codec": "video/x-h264",
        "width": 320,
        "height": 240,
        "frame_rate_numerator": 30,
        "frame_rate_denominator": 1,
        "pixel_aspect_ratio_numerator": 1,
        "pixel_aspect_ratio_denominator": 1,
        "variable_frame_rate": false
      }
    ],
    "audio_streams": [
      {
        "index": 0,
        "codec": "audio/mpeg, mpegversion=(int)4",
        "channels": 2,
        "sample_rate_hz": 48000
      }
    ]
  },
  "warnings": [],
  "execution": {
    "tool_contract": "probe_video@0.1.0",
    "pipeline": "media-discoverer",
    "configuration": "finite-video-poc-v1",
    "reproducibility": "deterministic",
    "model_profile": null
  },
  "metrics": {
    "elapsed_ns": 2819891
  },
  "error": null
}
```

The MCP exchange around it reports `resultType="complete"` and `isError=false`.

**How this example was produced, and what it proves.** The envelope came out of the real
request, resolver, service, and result-translation path against the committed fixture
[`tests/media/h264-aac-2s.mp4`](../../tests/media/h264-aac-2s.mp4). The host has no GStreamer by
design, so the `data` block was supplied by a discoverer stub returning the fixture's committed
manifest [`tests/media/h264-aac-2s.json`](../../tests/media/h264-aac-2s.json) rather than by a live
decode; the container run in
`tests/integration/test_probe_video.py::test_probe_video_reports_known_mp4_streams` asserts the
same stream facts — including both stream indexes, which that test now asserts — against real
`GstPbutils`. The manifest records neither stream index nor the pixel aspect ratio; the indexes come
from the per-type numbering above and are pinned by that test, while the aspect ratio and
variable-rate flag are what the discoverer reports for this constant-rate square-pixel fixture and
are not separately asserted for it. `operation_id` and `metrics.elapsed_ns` vary per call;
everything else above is stable for this fixture.

## The Failure Envelope

Send the same request with a wrong `expected_sha256`:

```json
{
  "status": "error",
  "operation_id": "tUXUUsz12I0eU6kQvd3oRhWo",
  "source": null,
  "data": null,
  "warnings": [],
  "execution": {
    "tool_contract": "probe_video@0.1.0",
    "pipeline": "media-discoverer",
    "configuration": "finite-video-poc-v1",
    "reproducibility": "deterministic",
    "model_profile": null
  },
  "metrics": {
    "elapsed_ns": 1797528
  },
  "error": {
    "code": "SOURCE_CHECKSUM_MISMATCH",
    "category": "source",
    "message": "The source checksum does not match.",
    "retryable": false
  }
}
```

Here the MCP exchange reports `resultType="complete"` and `isError=true`.

## The Three Rules the Envelope Enforces

Both envelopes above report `resultType="complete"` while one carries `status="error"`, and each rule
below is visible in that pair:

- `resultType` and `status` are separate vocabularies, and `complete` belongs only to the first.
- The status decides which of `data` and `error` may be present —
  [the truth table](contract-semantics.md#result-and-error-semantics).
- Every result carries lineage, failures included: `execution` above survives the checksum refusal, and
  `source` is `null` because nothing was verified.

Two conventions are visible in the same payloads: media time is integer nanoseconds (`duration_ns`,
never float seconds) with unknown as `null` rather than zero
([time semantics](contract-semantics.md#time-semantics)), and `source_id` is the content digest,
so the same bytes under a different path are the same source.

## Run It Yourself

```bash
make test-one TEST=tests/protocol/test_probe_video.py
make test-integration
```

The first runs on the host against a fake discoverer and proves the contract, handler, and
schema. The second runs the real GStreamer path in the pinned container. That split — prove the
contract cheaply, then prove the media — is this repository's core testing habit.

## Next

| You want to | Read |
|---|---|
| call any other tool, and understand what it needs first | [Tool API Reference](tool-api.md) |
| know which failures a tool may return | [Failure Code Registry](error-codes.md) |
| know the frozen limits and time rules | [Tool Contract Semantics](contract-semantics.md) |
| know how the transport behaves, and how to cancel | [Transport](transport.md) |
