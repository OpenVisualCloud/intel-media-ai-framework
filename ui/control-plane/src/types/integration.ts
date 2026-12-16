// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { ServiceStatus } from "./status";

/** Keys of runtimeConfig.integrations. Resolved centrally, never hardcoded in pages. */
export type IntegrationUrlKey =
  | "litellmUrl"
  | "flowiseUrl"
  | "langflowUrl"
  | "rayDashboardUrl"
  | "grafanaUrl"
  | "langfuseUrl"
  | "kubernetesDashboardUrl"
  | "pgAdminUrl"
  | "mcpSearchUrl"
  | "mcpMediaUrl"
  | "mcpCurationUrl";

export type ManagementMode = "external-dashboard" | "internal-page" | "placeholder";

export interface IntegrationAction {
  label: string;
  type: "open-external" | "navigate-internal" | "disabled";
  /** Route path for navigate-internal. Unused for open-external. */
  target?: string;
}

export interface IntegrationCardModel {
  id: string;
  name: string;
  description: string;
  status: ServiceStatus;
  summary?: string;
  enabled: boolean;
  managementMode: ManagementMode;
  externalUrlKey?: IntegrationUrlKey;
  primaryAction?: IntegrationAction;
  secondaryAction?: {
    label: string;
    type: "navigate-internal" | "disabled";
    target?: string;
  };
}

export interface ServiceReadiness {
  id: string;
  name: string;
  category: string;
  status: ServiceStatus;
  serving?: boolean;
  summary: string;
  details?: string;
  integrationId?: string;
}
