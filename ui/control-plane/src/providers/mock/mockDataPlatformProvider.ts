// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { shownOnPlatform } from "../../config/platformVisibility";
import { mockDataAdminIntegrations, mockDataServices } from "../../mocks/dataServices";
import type { DataPlatformService } from "../../services/serviceContracts";
import { respond } from "./mockLatency";

export const mockDataPlatformProvider: DataPlatformService = {
  getDataServices: () => respond(mockDataServices.filter(shownOnPlatform)),
  getAdminIntegrations: () => respond(mockDataAdminIntegrations.filter(shownOnPlatform)),
};
