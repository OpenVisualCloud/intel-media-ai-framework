// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { mockAdvancedComponents, mockObservabilityIntegrations } from "../../mocks/observability";
import type { ObservabilityService } from "../../services/serviceContracts";
import { respond } from "./mockLatency";

export const mockObservabilityProvider: ObservabilityService = {
  getObservabilityIntegrations: () => respond(mockObservabilityIntegrations),
  getAdvancedComponents: () => respond(mockAdvancedComponents),
};
