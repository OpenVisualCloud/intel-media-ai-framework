// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { IntegrationUrlKey } from "./integration";
import type { ServiceStatus } from "./status";

export type DataServiceKind = "relational" | "cache" | "component-storage";

/** Scope keeps topology neutral: shared vs component-owned, never "one database". */
export type DataServiceScope = "imf-shared" | "component-owned";

export interface DataServiceSummary {
  id: string;
  name: string;
  kind: DataServiceKind;
  scope: DataServiceScope;
  status: ServiceStatus;
  /** e.g. "Relational and vector data service" */
  purpose: string;
  /** Capabilities of the service, e.g. pgvector on PostgreSQL. */
  capabilities?: string[];
  owner?: string;
  /** Marked when architecture ownership is not finalized. */
  architecturePending?: boolean;
  note?: string;
}

export interface DataAdminIntegration {
  id: string;
  name: string;
  description: string;
  status: ServiceStatus;
  externalUrlKey: IntegrationUrlKey;
  note?: string;
}
