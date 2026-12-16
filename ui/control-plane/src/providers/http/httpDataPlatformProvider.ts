// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { runtimeConfig } from "../../config/runtimeConfig";
import type { DataPlatformService } from "../../services/serviceContracts";
import type { DataAdminIntegration, DataServiceSummary } from "../../types/dataService";
import type { ComponentId } from "./clusterCatalog";
import { getClusterSnapshot, type ClusterSnapshot } from "./clusterSnapshot";
import { readDataService, readProbeOnly, shownOnPlatform } from "./componentStatus";

function dataFields(snapshot: ClusterSnapshot, id: ComponentId) {
  const reading = readDataService(snapshot, id);
  return { status: reading.status, note: reading.summary };
}

/**
 * Live data services summary.
 *
 * Under Kubernetes each entry maps to the StatefulSets that back it, so a
 * stopped database is reflected instead of assumed healthy. Under Docker
 * PostgreSQL is read through LiteLLM, the search index through the MCP search
 * server; Redis and Flowise storage are hidden (shownOnPlatform).
 */
export function createHttpDataPlatformProvider(): DataPlatformService {
  return {
    async getDataServices(): Promise<DataServiceSummary[]> {
      const snapshot = await getClusterSnapshot();
      const docker = runtimeConfig.app.platformProfile === "docker";
      const { mcpSearchUrl } = runtimeConfig.integrations;
      const services: DataServiceSummary[] = [
        {
          id: "imf-postgresql",
          name: "Intel Media AI Framework PostgreSQL / pgvector",
          kind: "relational",
          scope: "imf-shared",
          ...dataFields(snapshot, "pgvector"),
          purpose: docker
            ? "Relational and vector data service (the toolkit's agentic-postgres). Databases: litellm (gateway state), agentdb (MCP search index)."
            : "Relational and vector data service",
          capabilities: ["pgvector"],
          architecturePending: !docker,
        },
        {
          id: "shared-redis",
          name: "Shared Intel Media AI Framework Redis",
          kind: "cache",
          scope: "imf-shared",
          ...dataFields(snapshot, "redis"),
          purpose: "Short-term or shared memory and caching role",
        },
        {
          id: "flowise-storage",
          name: "Flowise storage",
          kind: "component-storage",
          scope: "component-owned",
          ...dataFields(snapshot, "flowiseStorage"),
          purpose: "Flowise-owned storage and cache role",
          owner: "Flowise",
        },
      ];
      services.push({
        id: "litellm-storage",
        name: "LiteLLM storage",
        kind: "component-storage",
        scope: "component-owned",
        ...dataFields(snapshot, "litellmStorage"),
        purpose: docker
          ? "Gateway state: the litellm database in the shared PostgreSQL"
          : "Gateway state and cache role",
        owner: "LiteLLM",
      });
      if (mcpSearchUrl) {
        // The search server's /health runs a query on its database, so its probe is the index's status.
        const search = readProbeOnly(snapshot, "mcp-search");
        services.push({
          id: "mcp-search-index",
          name: "MCP search index",
          kind: "component-storage",
          scope: "component-owned",
          status: search.status,
          note: `Search server health check: ${search.summary}`,
          purpose: docker
            ? "Video search index: the agentdb database in the shared PostgreSQL, with pgvector"
            : "Video search index in PostgreSQL with pgvector",
          capabilities: ["pgvector"],
          owner: "Video Curation Search (MCP)",
        });
      }
      return services.filter(shownOnPlatform);
    },

    async getAdminIntegrations(): Promise<DataAdminIntegration[]> {
      const snapshot = await getClusterSnapshot();
      const pgAdmin = readProbeOnly(snapshot, "pgadmin");
      return [
        {
          id: "pgadmin",
          name: "pgAdmin",
          description: "PostgreSQL administration surface",
          status: pgAdmin.status,
          externalUrlKey: "pgAdminUrl",
          note: pgAdmin.summary,
        },
      ];
    },
  };
}
