// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { runtimeConfig } from "../config/runtimeConfig";
import { createMockProviders } from "../providers/mock/createMockProviders";
import { createHttpProviders } from "../providers/http/createHttpProviders";
import type { Services } from "./serviceContracts";

/**
 * Single composition point for domain services.
 *
 * `live` binds providers that read the real platform; `simulated` binds the
 * mock baseline. Pages and components are unchanged either way because they
 * depend only on the contracts in `serviceContracts.ts`.
 */
export function createServices(): Services {
  return runtimeConfig.app.dataSourceMode === "live" ? createHttpProviders() : createMockProviders();
}

export const services: Services = createServices();
