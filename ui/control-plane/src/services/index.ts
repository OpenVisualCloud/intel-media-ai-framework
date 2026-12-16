// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { services } from "./createServices";

/**
 * Domain service entry points used by pages.
 * Pages must import from here and never from `src/mocks`.
 */
export const platformService = services.platform;
export const modelService = services.models;
export const pipelineService = services.pipelines;
export const dataPlatformService = services.dataPlatform;
export const rayService = services.ray;
export const observabilityService = services.observability;
export const configurationService = services.configuration;

export type * from "./serviceContracts";
