// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { Services } from "../../services/serviceContracts";
import { createHttpPlatformProvider } from "./httpPlatformProvider";
import { createHttpModelProvider } from "./httpModelProvider";
import { createHttpPipelineProvider } from "./httpPipelineProvider";
import { createHttpDataPlatformProvider } from "./httpDataPlatformProvider";
import { createHttpRayProvider } from "./httpRayProvider";
import { createHttpObservabilityProvider } from "./httpObservabilityProvider";
import { createHttpConfigurationProvider } from "./httpConfigurationProvider";

/**
 * Live provider set.
 *
 * Every status returned by these providers is read at request time from the
 * LiteLLM gateway, the Kubernetes API and HTTP reachability probes. All calls
 * travel through same-origin proxy paths, so the browser never needs to trust
 * an upstream certificate or negotiate cross-origin access itself.
 *
 * Sources that cannot be read produce "unknown"; no value is ever assumed.
 */
export function createHttpProviders(): Services {
  return {
    platform: createHttpPlatformProvider(),
    models: createHttpModelProvider(),
    pipelines: createHttpPipelineProvider(),
    dataPlatform: createHttpDataPlatformProvider(),
    ray: createHttpRayProvider(),
    observability: createHttpObservabilityProvider(),
    configuration: createHttpConfigurationProvider(),
  };
}
