// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { PlatformService } from "../../services/serviceContracts";
import type { IntegrationCardModel, ServiceReadiness } from "../../types/integration";
import { runtimeConfig } from "../../config/runtimeConfig";
import { ROUTES } from "../../app/routePaths";
import { getClusterSnapshot } from "./clusterSnapshot";
import {
  describeModelBackends,
  modelCatalogProblem,
  readGateway,
  readProbeOnly,
  readProbedService,
  readDataService,
  readMcpServers,
  readRay,
  langflowStatus,
  shownOnPlatform,
} from "./componentStatus";
import { worstStatus } from "./deriveStatus";
import { deriveModelHealth } from "./liteLlmClient";

/**
 * Live platform overview.
 *
 * Card layout and copy are fixed product decisions; only status and summary
 * text are computed from the platform.
 */

export function createHttpPlatformProvider(): PlatformService {
  return {
    async getIntegrations(): Promise<IntegrationCardModel[]> {
      const snapshot = await getClusterSnapshot();

      const gateway = readGateway(snapshot);
      const flowise = readProbedService(snapshot, "flowise");
      const langflow = readProbeOnly(snapshot, "langflow");
      const ray = readRay(snapshot);
      const grafana = readProbedService(snapshot, "grafana");
      const langfuse = readProbedService(snapshot, "langfuse");
      const dashboard = readProbedService(snapshot, "kubernetes-dashboard");
      // Redis is hidden under Docker, so it does not count towards Data Services there.
      const docker = runtimeConfig.app.platformProfile === "docker";
      const dataStatus = docker
        ? readDataService(snapshot, "pgvector").status
        : worstStatus(readDataService(snapshot, "pgvector").status, readDataService(snapshot, "redis").status);

      const items: IntegrationCardModel[] = [
        {
          id: "litellm",
          name: "LiteLLM",
          description: "Model and MCP management",
          status: gateway.status,
          summary: describeModelBackends(snapshot),
          enabled: true,
          managementMode: "external-dashboard",
          externalUrlKey: "litellmUrl",
          primaryAction: { label: "Open LiteLLM", type: "open-external" },
          secondaryAction: {
            label: "View details",
            type: "navigate-internal",
            target: ROUTES.modelsMcp,
          },
        },
        {
          id: "flowise",
          name: "Flowise",
          description: "Primary visual pipeline designer",
          status: flowise.status,
          summary: flowise.summary,
          enabled: true,
          managementMode: "external-dashboard",
          externalUrlKey: "flowiseUrl",
          primaryAction: { label: "Open Flowise", type: "open-external" },
          secondaryAction: {
            label: "View details",
            type: "navigate-internal",
            target: ROUTES.pipelineDesigner,
          },
        },
        {
          id: "langflow",
          name: "Langflow",
          description: "External pipeline designer",
          status: langflowStatus(),
          summary: langflow.summary,
          enabled: true,
          managementMode: "external-dashboard",
          externalUrlKey: "langflowUrl",
          primaryAction: { label: "Open Langflow", type: "open-external" },
          secondaryAction: {
            label: "View details",
            type: "navigate-internal",
            target: ROUTES.pipelineDesigner,
          },
        },
        {
          id: "data-services",
          name: "Data Services",
          description: "Relational, vector and cache services",
          status: dataStatus,
          summary: docker
            ? "PostgreSQL / pgvector summarised in Intel Media AI Framework"
            : "PostgreSQL / pgvector and Redis summarised in Intel Media AI Framework",
          enabled: true,
          managementMode: "internal-page",
          primaryAction: {
            label: "View details",
            type: "navigate-internal",
            target: ROUTES.dataServices,
          },
        },
        {
          id: "ray",
          name: "Ray",
          description: "Distributed execution",
          status: ray.status,
          summary: ray.summary,
          enabled: true,
          managementMode: "external-dashboard",
          externalUrlKey: "rayDashboardUrl",
          primaryAction: { label: "Open Ray Dashboard", type: "open-external" },
          secondaryAction: {
            label: "View details",
            type: "navigate-internal",
            target: ROUTES.distributedExecution,
          },
        },
        {
          id: "grafana",
          name: "Grafana",
          description: "Infrastructure metrics and logs",
          status: grafana.status,
          summary: grafana.summary,
          enabled: true,
          managementMode: "external-dashboard",
          externalUrlKey: "grafanaUrl",
          primaryAction: { label: "Open Grafana", type: "open-external" },
          secondaryAction: {
            label: "View details",
            type: "navigate-internal",
            target: ROUTES.observability,
          },
        },
        {
          id: "langfuse",
          name: "Langfuse",
          description: "LLM traces and model-call analysis",
          status: langfuse.status,
          summary: langfuse.summary,
          enabled: true,
          managementMode: "external-dashboard",
          externalUrlKey: "langfuseUrl",
          primaryAction: { label: "Open Langfuse", type: "open-external" },
          secondaryAction: {
            label: "View details",
            type: "navigate-internal",
            target: ROUTES.observability,
          },
        },
        {
          id: "kubernetes-dashboard",
          name: "Kubernetes Dashboard",
          description: "Optional independent cluster dashboard",
          status: dashboard.status,
          summary: dashboard.summary,
          enabled: true,
          managementMode: "external-dashboard",
          externalUrlKey: "kubernetesDashboardUrl",
          primaryAction: { label: "Open Dashboard", type: "open-external" },
        },
      ];
      return items.filter(shownOnPlatform);
    },

    async getServiceReadiness(): Promise<ServiceReadiness[]> {
      const snapshot = await getClusterSnapshot();
      const entries: ServiceReadiness[] = [];

      const push = (entry: ServiceReadiness) => {
        entries.push({ ...entry, serving: entry.status === "ready" });
      };

      push({
        id: "litellm",
        name: "LiteLLM",
        category: "Models & MCP",
        ...readGateway(snapshot),
        integrationId: "litellm",
      });

      for (const { id, name, status, summary, details } of readMcpServers(snapshot)) {
        push({ id, name: `MCP: ${name}`, category: "Models & MCP", status, summary, details });
      }

      push({
        id: "flowise",
        name: "Flowise",
        category: "Pipeline design",
        ...readProbedService(snapshot, "flowise"),
        integrationId: "flowise",
      });

      entries.push({
        id: "langflow",
        name: "Langflow",
        category: "Pipeline design",
        status: langflowStatus(),
        summary: "External designer, not managed by the Intel Media AI Framework deployment",
        details: readProbeOnly(snapshot, "langflow").summary,
        integrationId: "langflow",
      });

      push({
        id: "grafana",
        name: "Grafana",
        category: "Observability",
        ...readProbedService(snapshot, "grafana"),
        integrationId: "grafana",
      });

      push({
        id: "langfuse",
        name: "Langfuse",
        category: "Observability",
        ...readProbedService(snapshot, "langfuse"),
        integrationId: "langfuse",
      });

      push({
        id: "ray-cluster",
        name: "Ray Cluster",
        category: "Distributed execution",
        ...readRay(snapshot),
        integrationId: "ray",
      });

      push({
        id: "kubernetes-dashboard",
        name: "Kubernetes Dashboard",
        category: "Cluster",
        ...readProbedService(snapshot, "kubernetes-dashboard"),
        integrationId: "kubernetes-dashboard",
      });

      push({
        id: "postgresql",
        name: "PostgreSQL / pgvector",
        category: "Data services",
        ...readDataService(snapshot, "pgvector"),
        details: "Feature coming soon.",
        integrationId: "data-services",
      });

      push({
        id: "shared-redis",
        name: "Shared Redis",
        category: "Data services",
        ...readDataService(snapshot, "redis"),
        integrationId: "data-services",
      });

      push({
        id: "pgadmin",
        name: "pgAdmin",
        category: "Data services",
        ...readProbeOnly(snapshot, "pgadmin"),
        integrationId: "data-services",
      });

      const catalogProblem = modelCatalogProblem(snapshot);
      if (catalogProblem && snapshot.liteLlm.configured) {
        // An unreadable catalogue is reported, never silently shown as empty.
        push({
          id: "model-catalog",
          name: "Model catalog",
          category: "Models",
          status: "unknown",
          summary: "Model backends could not be listed",
          details: catalogProblem,
        });
      }

      const health = snapshot.liteLlm.health;
      for (const modelId of snapshot.liteLlm.modelIds ?? []) {
        const verdict = deriveModelHealth(modelId, health);

        push({
          id: modelId,
          name: modelId.split("/").pop() ?? modelId,
          category: "Models",
          status: verdict.status,
          summary:
            verdict.status === "ready"
              ? "Backend responded to the gateway health check"
              : verdict.status === "unavailable"
                ? "Listed by the gateway, backend did not respond"
                : "Backend state could not be determined",
          details: verdict.note,
        });
      }

      return entries.filter(shownOnPlatform);
    },
  };
}
