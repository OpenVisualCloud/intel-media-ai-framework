# Requirements and traceability

This document lists what the Media AI Framework 26.12 must do, and which tests show that it does. It is the project's
requirement traceability matrix.

The requirements are the features in the [test plan](test_plan.md) and the security objectives in the
[threat model](threat_model.md#5-security-objectives). The threat model also describes the controls that meet each
objective and the known limitations of this release; this document does not repeat them.

## Contents

1. [Requirements](#1-requirements)
2. [Test index](#2-test-index)
3. [Keeping this document current](#3-keeping-this-document-current)

## 1. Requirements

### Features

| ID | Requirement |
|---|---|
| F1 | **Media tools:** probe, sample frames, clip, chunk, extract audio, detect and track objects, OCR, captioning and speech transcription, as MCP tools |
| F2 | **One-call indexing:** a background job indexes a whole video, so frames, captions and transcripts never fill the agent's context |
| F3 | **Hybrid search:** vector similarity and keyword search with reranking, plus the evidence behind every match |
| F4 | **Local models:** vision, speech, embedding, reranking and reasoning models served on CPU behind a LiteLLM gateway |
| F5 | **Traceable results:** every answer points back to the exact source file (by SHA-256) and to the nanosecond |
| F6 | **Easy to deploy:** a one-command installer for a single host, deployed with Docker Compose |

### Security objectives

| ID | Objective |
|---|---|
| SO1 | Media and derived-data confidentiality |
| SO2 | Index, pipeline, and agent integrity |
| SO3 | Credential and secret protection |
| SO4 | Service access control and isolation |
| SO5 | Supply-chain and model integrity |
| SO6 | Host and container containment |
| SO7 | Service availability and resource bounds |
| SO8 | Accountability and data lifecycle control |

## 2. Test index

Every test module of the MCP servers, the end-to-end scenarios, Florence-2 and the installer, with the requirements
it verifies. The self-tests of the test harness are not listed, except those that check the product: the Compose
policy's, which proves the rules the trivy hook applies to every Compose file, and those of `mcp-servers/up.sh` and
its host preparation (`mcp-servers/lib/host_setup.py`). Run commands for each suite are in the
[test plan](test_plan.md).

### media-processing

#### Unit tests: `mcp-servers/media-processing/tests/unit/`

| Module | Verifies |
|---|---|
| `test_artifact_conflict` | F1 |
| `test_artifact_provenance` | F5, SO1, SO6 |
| `test_artifact_read_path` | F5, SO1, SO3, SO6, SO7 |
| `test_artifact_store` | F5, SO1, SO6 |
| `test_asset_admission` | F4, SO5 |
| `test_audio_pieces` | F1, F5 |
| `test_caption_batch` | F1, SO7 |
| `test_caption_batch_stress` | F1 |
| `test_compose_service` | F6 |
| `test_composition` | F4, SO5 |
| `test_configuration` | F1, F4, SO1, SO2, SO4, SO5, SO6, SO7 |
| `test_configuration_artifact_store` | F6, SO7 |
| `test_crop_geometry` | F1 |
| `test_ctc_digits` | F1 |
| `test_decoded_timestamp_guard` | F1, F5 |
| `test_demux_stream_linker` | Supporting |
| `test_describe_model` | F4, SO5 |
| `test_detect_batching` | F1 |
| `test_determinism_coverage` | Supporting |
| `test_documentation` | Supporting |
| `test_example_cooccurrence` | F1 |
| `test_frame_ocr` | F1, SO7 |
| `test_frame_sampling` | F1 |
| `test_graph_runner` | Supporting |
| `test_gst_audio` | F1, SO7 |
| `test_gst_chunk` | F1 |
| `test_gst_clip` | F1 |
| `test_gst_detections` | F1 |
| `test_gst_discover` | F1 |
| `test_gst_events` | F1 |
| `test_gst_metadata` | F1 |
| `test_gst_native_bindings` | Supporting |
| `test_http_protocol_guard` | F1, SO4, SO7 |
| `test_idempotency_retention` | SO7 |
| `test_idempotency_storage` | F1 |
| `test_idempotent_operation` | SO1, SO3, SO7 |
| `test_inference_client` | F1, F4, F5, SO1, SO3, SO7 |
| `test_inference_speed` | SO7 |
| `test_inference_threads` | F1 |
| `test_inference_warmup` | F4 |
| `test_media_fixtures` | Supporting |
| `test_media_guard` | Supporting |
| `test_model_acquisition` | F4, SO1, SO3, SO5 |
| `test_model_profile` | F4, SO5 |
| `test_model_profile_failure` | F4 |
| `test_mp4_timestamps` | F1, SO7 |
| `test_ocr_canvas` | F1 |
| `test_operation_gates` | SO7 |
| `test_package_layering` | Supporting |
| `test_pipeline_lifecycle` | Supporting |
| `test_pre_encode_filter` | F1 |
| `test_python_dependency_policy` | SO5 |
| `test_runtime_image_pin` | SO5 |
| `test_source_policy` | F5, SO1, SO6, SO7 |
| `test_tool_surface` | F1 |
| `test_track_analysis_rate` | F1, SO7 |
| `test_track_appearance` | F1 |
| `test_track_composition` | F1 |
| `test_track_metadata` | F1 |
| `test_tracker` | F1 |
| `test_transcribable_audio` | F1, SO7 |
| `test_transcript_mapping` | F1 |
| `test_webvtt_subtitles` | F1, SO7 |
| `test_workspace_listing` | F1, SO1, SO3, SO6, SO7 |

#### Contract tests: `mcp-servers/media-processing/tests/contract/`

| Module | Verifies |
|---|---|
| `test_advertised_descriptions` | F1 |
| `test_artifact_ref` | F5 |
| `test_caption_contract` | F1, F5, SO7 |
| `test_chunk_video_contract` | F1 |
| `test_clip_video_contract` | F1, F5 |
| `test_detections_contract` | F1, F5, SO7 |
| `test_extract_audio_contract` | F1, SO7 |
| `test_generated_tool_reference` | F1 |
| `test_ocr_contract` | F1, F5, SO7 |
| `test_probe_audio_contract` | F1, F5 |
| `test_probe_video_contract` | F1, F5 |
| `test_published_schemas` | F1, SO1, SO6 |
| `test_sample_frames_contract` | F1 |
| `test_tracks_contract` | F1, F5, SO7 |
| `test_transcript_contract` | F1, F5, SO1, SO6, SO7 |
| `test_workspace_contract` | F1 |

#### Protocol tests: `mcp-servers/media-processing/tests/protocol/`

| Module | Verifies |
|---|---|
| `test_capacity_configuration` | F1, SO7 |
| `test_caption_image` | F1, F4, F5, SO1, SO2, SO5, SO6, SO7 |
| `test_chunk_video` | F1, SO1, SO6, SO7 |
| `test_clip_video` | F1, SO1, SO6 |
| `test_detect_objects` | F1, F5, SO1, SO6, SO7 |
| `test_detect_video_events` | F1, F5, SO7 |
| `test_discovery` | F1, SO7 |
| `test_extract_audio` | F1, SO1, SO6, SO7 |
| `test_http_transport` | F1, SO4, SO7 |
| `test_list_workspace_inputs` | F1, SO1, SO3 |
| `test_probe_audio` | F1, SO1, SO6, SO7 |
| `test_probe_video` | F1, SO1, SO6, SO7 |
| `test_run_frame_ocr` | F1, F4, F5, SO1, SO5, SO6, SO7 |
| `test_sample_frames` | F1, F5, SO1, SO6, SO7 |
| `test_stdio_entry_point` | F1 |
| `test_track_objects` | F1, F4, F5, SO1, SO5, SO6, SO7 |
| `test_transcribe_audio` | F1, F4, F5, SO1, SO2, SO5, SO6, SO7 |

#### Integration tests: `mcp-servers/media-processing/tests/integration/`

| Module | Verifies |
|---|---|
| `test_artifact_determinism` | F1 |
| `test_bframe_seek` | F1 |
| `test_chunk_video` | F1, SO7 |
| `test_clip_video` | F1, F5, SO7 |
| `test_detect_objects` | F1, F4, SO1, SO5, SO6 |
| `test_example_cooccurrence` | F1 |
| `test_extract_audio` | F1, SO7 |
| `test_extract_audio_gaps` | F1, F5 |
| `test_gst_initialization` | F1 |
| `test_inference_threads` | F1 |
| `test_probe_audio` | F1, SO7 |
| `test_probe_video` | F1, SO1, SO6, SO7 |
| `test_run_frame_ocr` | F1 |
| `test_sample_frames` | F1, F5, SO7 |
| `test_sample_frames_pre_encode_filter` | F1 |
| `test_timestamp_discontinuity` | F1 |
| `test_track_objects` | F1, F5 |

#### Fault-injection tests: `mcp-servers/media-processing/tests/fault/`

| Module | Verifies |
|---|---|
| `test_bframe_seek_cleanup` | F1 |
| `test_chunk_video_cleanup` | F1, SO7 |
| `test_clip_video_cleanup` | F1, SO7 |
| `test_detect_objects_cleanup` | F1 |
| `test_detect_video_events_teardown` | F1, SO7 |
| `test_pipeline_cleanup` | F1, SO7 |
| `test_run_frame_ocr_cleanup` | F1 |
| `test_sample_frames_cleanup` | F1, SO7 |
| `test_state_wait_failure_codes` | SO7 |
| `test_track_objects_cleanup` | F1, SO7 |

#### Fuzz tests: `mcp-servers/media-processing/tests/fuzz/`

| Module | Verifies |
|---|---|
| `test_fuzz` | SO1, SO4, SO6, SO7 |

### media-curation

#### Unit tests: `mcp-servers/media-curation/tests/unit/`

| Module | Verifies |
|---|---|
| `test_bundles` | F2 |
| `test_calllog` | F2 |
| `test_dependency_lock` | SO5 |
| `test_pipeline` | F2, F4, SO2, SO7, SO8 |
| `test_plan` | F2, SO1, SO2, SO3, SO5, SO7 |
| `test_speech_beside_frames` | F2 |
| `test_upstream` | SO7 |
| `test_worker_stored_plan` | SO7 |

#### Contract tests: `mcp-servers/media-curation/tests/contract/`

| Module | Verifies |
|---|---|
| `test_http_security` | SO1, SO3, SO4 |
| `test_tool_arguments` | F2, F4, SO1, SO2, SO3, SO5, SO6, SO7 |
| `test_tool_surface` | F2, SO7 |
| `test_upstream_limits` | F2, SO2, SO5, SO7 |

#### Integration tests: `mcp-servers/media-curation/tests/integration/`

| Module | Verifies |
|---|---|
| `test_job_store` | F2, SO7 |
| `test_schema` | SO2, SO8 |
| `test_tools` | F2, SO1, SO6, SO7 |
| `test_worker` | F2 |

#### Fuzz tests: `mcp-servers/media-curation/tests/fuzz/`

| Module | Verifies |
|---|---|
| `test_fuzz` | SO7 |

### video-curation-search

#### Unit tests: `mcp-servers/video-curation-search/tests/unit/`

| Module | Verifies |
|---|---|
| `test_app_lifespan` | Supporting |
| `test_compose_stack` | SO2, SO4, SO6, SO8 |
| `test_config_defaults` | F3, SO1, SO2, SO8 |
| `test_create_text_embedding_tool` | F3, SO2, SO8 |
| `test_default_tenant` | SO2, SO8 |
| `test_delete_content_tool` | F3, SO2, SO8 |
| `test_dependency_lock` | SO5 |
| `test_embeddings` | F3 |
| `test_fuse` | F3, F5, SO7 |
| `test_get_index_state_tool` | F3, SO2, SO7, SO8 |
| `test_index_chunk_embedding_batching` | F3 |
| `test_index_chunk_tool` | F3, SO1, SO3 |
| `test_ingest` | F3, SO1 |
| `test_model_selection_tools` | F3, SO2, SO5, SO7, SO8 |
| `test_profiles` | F3, SO2, SO5 |
| `test_purge_traces_command` | SO2, SO8 |
| `test_ranking` | F3 |
| `test_reindex_tool` | F3 |
| `test_retrieve_evidence_tool` | F3, SO1, SO2, SO7, SO8 |
| `test_search_tool` | F3, SO1, SO2, SO7, SO8 |
| `test_server_plumbing` | SO1, SO2, SO3, SO7, SO8 |
| `test_wire` | F5 |

#### Contract tests: `mcp-servers/video-curation-search/tests/contract/`

| Module | Verifies |
|---|---|
| `test_advertised_descriptions` | F5 |
| `test_advertised_surface` | SO2, SO5, SO7, SO8 |
| `test_caller_facing_errors` | SO1, SO3, SO7 |
| `test_classification_surface` | F3, SO1 |
| `test_delete_content_surface` | F3, SO1, SO2, SO7, SO8 |
| `test_description_constants` | Supporting |
| `test_http_security` | SO1, SO3, SO4 |
| `test_index_chunk_surface` | F3, SO7 |
| `test_read_path_surface` | F3, SO1, SO7 |
| `test_reindex_surface` | F3, SO7 |
| `test_upstream_mirror` | F3, SO7 |

#### Integration tests: `mcp-servers/video-curation-search/tests/integration/`

| Module | Verifies |
|---|---|
| `test_app_lifespan` | Supporting |
| `test_artifact_upsert` | F3 |
| `test_captions_ordering` | F3 |
| `test_classification` | F3, SO1 |
| `test_concurrent_requests_are_not_serialized` | Supporting |
| `test_db_session_timeouts` | SO7 |
| `test_delete_content` | F3, SO2, SO8 |
| `test_dense_leg_ann_under_return` | F3 |
| `test_embedding_dimension_check` | F3 |
| `test_evidence_window_paging` | F3 |
| `test_index_state_ordering` | F3 |
| `test_model_selection` | F3, SO2, SO5, SO7, SO8 |
| `test_moment_replay` | F3 |
| `test_observation_cascade` | F3 |
| `test_pool_capacity_and_lifetime` | SO7 |
| `test_read_path` | F3, SO2, SO8 |
| `test_reindex_batching` | F3 |
| `test_reindex_namespace` | F3, SO2, SO8 |
| `test_reindex_races` | F3 |
| `test_schema_baseline` | SO2, SO8 |
| `test_search_time_and_source_type_filter` | F3 |
| `test_search_trace` | F3, SO2, SO8 |
| `test_shutdown_drains_in_flight_calls` | Supporting |
| `test_smoke` | F3 |
| `test_source_time_index` | F5 |
| `test_sparse_leg_prose_query` | F3 |
| `test_tenant_isolation` | SO2, SO8 |
| `test_time_span_constraint` | F5 |
| `test_trace_retention` | SO2, SO8 |
| `test_transcript_evidence_policy` | F3 |
| `test_transcript_requires_its_audio_artifact` | F3 |
| `test_transcript_segment_evidence` | F3 |
| `test_write_path` | F3 |

#### Fuzz tests: `mcp-servers/video-curation-search/tests/fuzz/`

| Module | Verifies |
|---|---|
| `test_fuzz` | SO1, SO2, SO3, SO7, SO8 |

### End-to-end: `tests/scenarios/e2e/`

| Module | Verifies |
|---|---|
| `test_agent` | F2, F3 |
| `test_curation` | F2, F3, F5, SO1 |
| `test_media_processing` | F1 |
| `test_model_profiles` | F1, F4, F5, SO2, SO5, SO7 |
| `test_stack` | F1, F6, SO4 |

### Workspace ownership: `tests/scenarios/ownership/`

| Module | Verifies |
|---|---|
| `test_workspace_ownership` | F2, F6, SO7 |

### Florence-2: `plugins/florence2/tests/`

| Module | Verifies |
|---|---|
| `test_images` | SO6, SO7 |
| `test_metrics` | Supporting |
| `test_pool` | F4 |

### Installer: `plugins/tests/`

| Module | Verifies |
|---|---|
| `test-engine-cpus.sh` | F6 |
| `test-installer-options.sh` | F6 |

### Compose policy and up.sh: `tests/selftests/`

| Module | Verifies |
|---|---|
| `test_compose_policy` | SO3, SO4, SO6 |
| `test_host_setup` | F6 |
| `test_up_sh` | F6 |
| `test_workspace_setup` | F6 |

## 3. Keeping this document current

When you add a test module, add a row for it to the [test index](#2-test-index), in the table for its directory. Name
the requirements it verifies, or write `Supporting` when it tests internals that no requirement names.

The `requirements` check, part of `./check.sh` and CI, fails when:

- a test module is missing from the index, or the index lists a module that does not exist;
- a row names an ID that this document does not define;
- a requirement has no test module;
- a module whose tests are marked `security` names no security objective.

To review the matrix in a spreadsheet, export one row per requirement and test module:

```bash
python3 -I .github/linters/bin/check_requirements.py --csv traceability.csv
```
