// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { DataAdminIntegration, DataServiceSummary } from "../types/dataService";

/** Editable development baseline. Only mock providers may import this file. */
export const mockDataServices: DataServiceSummary[] = [
  {
    id: "imf-postgresql",
    name: "Intel Media AI Framework PostgreSQL / pgvector",
    kind: "relational",
    scope: "imf-shared",
    status: "ready",
    purpose: "Relational and vector data service",
    capabilities: ["pgvector"],
    architecturePending: true,
    note: "Database topology and integration ownership are not finalised.",
  },
  {
    id: "shared-redis",
    name: "Shared Intel Media AI Framework Redis",
    kind: "cache",
    scope: "imf-shared",
    status: "ready",
    purpose: "Short-term or shared memory and caching role",
  },
  {
    id: "flowise-storage",
    name: "Flowise storage",
    kind: "component-storage",
    scope: "component-owned",
    status: "ready",
    purpose: "Flowise-owned storage and cache role",
    owner: "Flowise",
  },
  {
    id: "litellm-storage",
    name: "LiteLLM storage",
    kind: "component-storage",
    scope: "component-owned",
    status: "ready",
    purpose: "Gateway state and cache role",
    owner: "LiteLLM",
  },
];

export const mockDataAdminIntegrations: DataAdminIntegration[] = [
  {
    id: "pgadmin",
    name: "pgAdmin",
    description: "PostgreSQL administration surface",
    status: "not-configured",
    externalUrlKey: "pgAdminUrl",
    note: "Database administration integration is planned.",
  },
];
