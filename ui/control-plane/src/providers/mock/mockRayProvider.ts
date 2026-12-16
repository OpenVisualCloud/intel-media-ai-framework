// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { mockRayClusterSummary } from "../../mocks/ray";
import type { RayService } from "../../services/serviceContracts";
import { respond } from "./mockLatency";

export const mockRayProvider: RayService = {
  getClusterSummary: () => respond(mockRayClusterSummary),
};
