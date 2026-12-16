// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { Services } from "../../services/serviceContracts";
import { mockPlatformProvider } from "./mockPlatformProvider";
import { mockModelProvider } from "./mockModelProvider";
import { mockPipelineProvider } from "./mockPipelineProvider";
import { mockDataPlatformProvider } from "./mockDataPlatformProvider";
import { mockRayProvider } from "./mockRayProvider";
import { mockObservabilityProvider } from "./mockObservabilityProvider";
import { mockConfigurationProvider } from "./mockConfigurationProvider";

export function createMockProviders(): Services {
  return {
    platform: mockPlatformProvider,
    models: mockModelProvider,
    pipelines: mockPipelineProvider,
    dataPlatform: mockDataPlatformProvider,
    ray: mockRayProvider,
    observability: mockObservabilityProvider,
    configuration: mockConfigurationProvider,
  };
}
