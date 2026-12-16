// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { shownOnPlatform } from "../../config/platformVisibility";
import { mockIntegrations } from "../../mocks/integrations";
import { mockReadiness } from "../../mocks/readiness";
import type { PlatformService } from "../../services/serviceContracts";
import { respond } from "./mockLatency";

export const mockPlatformProvider: PlatformService = {
  getIntegrations: () => respond(mockIntegrations.filter(shownOnPlatform)),
  getServiceReadiness: () => respond(mockReadiness.filter(shownOnPlatform)),
};
