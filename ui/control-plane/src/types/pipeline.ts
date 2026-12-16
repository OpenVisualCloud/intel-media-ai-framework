// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { IntegrationUrlKey } from "./integration";
import type { ServiceStatus } from "./status";

export type DesignerRole = "primary" | "optional";
export type DesignerOwnership = "imf-managed" | "external";

export interface DesignerIntegration {
  id: string;
  name: string;
  description: string;
  role: DesignerRole;
  ownership: DesignerOwnership;
  status: ServiceStatus;
  externalUrlKey: IntegrationUrlKey;
  note?: string;
}

/** Planned registry columns. Not operational in V0. */
export interface PipelineRegistryPlaceholder {
  title: string;
  description: string;
  plannedFields: string[];
}
