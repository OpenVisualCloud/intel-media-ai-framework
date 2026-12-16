// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { getPlatformProfileLabel, runtimeConfig } from "../../config/runtimeConfig";
import type { ConfigurationService } from "../../services/serviceContracts";
import type {
  ComponentEnablement,
  ComponentEnablementState,
  ConfigurationPreview,
  CredentialReference,
  IntegrationEndpoint,
  SourceFilePreview,
} from "../../types/configuration";
import type { ServiceStatus } from "../../types/status";
import { MCP_SERVERS } from "./clusterCatalog";
import { getClusterSnapshot, type ClusterSnapshot } from "./clusterSnapshot";
import {
  readDataService,
  readGateway,
  readMcpServers,
  readProbeOnly,
  readProbedService,
  readRay,
  langflowStatus,
  shownOnPlatform,
} from "./componentStatus";

/**
 * Live configuration preview.
 *
 * The view stays read-only. Component enablement is derived from the same
 * readings as every other page, so the preview cannot disagree with them.
 * Endpoints and credentials remain references only, never values.
 */

/** Map a runtime status onto the narrower enablement vocabulary. */
function toEnablement(status: ServiceStatus): ComponentEnablementState {
  switch (status) {
    case "ready":
    case "degraded":
      return "enabled";
    case "unavailable":
      return "unavailable";
    case "not-configured":
      return "not-configured";
    case "external":
      return "external";
    default:
      return "unknown";
  }
}

function buildComponents(snapshot: ClusterSnapshot): ComponentEnablement[] {
  const entries: {
    id: string;
    name: string;
    status: ServiceStatus;
    note?: string;
  }[] = [
    { id: "litellm", name: "LiteLLM", status: readGateway(snapshot).status },
    {
      id: "flowise",
      name: "Flowise",
      status: readProbedService(snapshot, "flowise").status,
    },
    {
      id: "langflow",
      name: "Langflow",
      status: langflowStatus(),
      note: "External designer managed outside the Intel Media AI Framework deployment",
    },
    { id: "ray", name: "Ray", status: readRay(snapshot).status },
    {
      id: "grafana",
      name: "Grafana",
      status: readProbedService(snapshot, "grafana").status,
    },
    {
      id: "langfuse",
      name: "Langfuse",
      status: readProbedService(snapshot, "langfuse").status,
    },
    {
      id: "kubernetes-dashboard",
      name: "Kubernetes Dashboard",
      status: readProbedService(snapshot, "kubernetes-dashboard").status,
    },
    {
      id: "postgresql",
      name: "PostgreSQL / pgvector",
      status: readDataService(snapshot, "pgvector").status,
      note: "Feature coming soon.",
    },
    {
      id: "redis",
      name: "Redis",
      status: readDataService(snapshot, "redis").status,
    },
    {
      id: "pgadmin",
      name: "pgAdmin",
      status: readProbeOnly(snapshot, "pgadmin").status,
    },
    ...readMcpServers(snapshot).map(({ id, name, status }) => ({
      id,
      name: `MCP: ${name}`,
      status,
    })),
  ];

  return entries.filter(shownOnPlatform).map(({ id, name, status, note }) => ({
    id,
    name,
    state: toEnablement(status),
    note,
  }));
}

const ENDPOINTS: IntegrationEndpoint[] = [
  { id: "litellm", name: "LiteLLM", urlKey: "litellmUrl" },
  { id: "flowise", name: "Flowise", urlKey: "flowiseUrl" },
  { id: "langflow", name: "Langflow", urlKey: "langflowUrl" },
  { id: "ray", name: "Ray Dashboard", urlKey: "rayDashboardUrl" },
  { id: "grafana", name: "Grafana", urlKey: "grafanaUrl" },
  { id: "langfuse", name: "Langfuse", urlKey: "langfuseUrl" },
  {
    id: "kubernetes-dashboard",
    name: "Kubernetes Dashboard",
    urlKey: "kubernetesDashboardUrl",
  },
  { id: "pgadmin", name: "pgAdmin", urlKey: "pgAdminUrl" },
  ...MCP_SERVERS.map(({ id, name, urlKey }) => ({
    id,
    name: `MCP: ${name}`,
    urlKey,
  })),
];

/**
 * Credentials the control plane itself uses. Credentials owned by the platform
 * services are managed by the toolkit and are not visible here, so none are
 * claimed. References only: no secret value is ever read or displayed.
 */
function buildCredentials(snapshot: ClusterSnapshot): CredentialReference[] {
  const { errors, health } = snapshot.liteLlm;
  const rejected = errors.health?.status === 401 || errors.health?.status === 403;

  const credentials: CredentialReference[] = [
    {
      id: "litellm",
      service: "LiteLLM gateway (read-only calls)",
      // Accepted when an authenticated read succeeded; a rejection means the
      // key is missing or wrong. Otherwise the gateway could not be asked.
      configured: Boolean(health) && !rejected,
      sourceType: "Control plane server environment",
      referenceName: "IMF_LITELLM_API_KEY",
    },
  ];

  if (runtimeConfig.app.platformProfile === "kubernetes") {
    credentials.push({
      id: "kubernetes",
      service: "Kubernetes API (read-only calls)",
      configured: !snapshot.kubernetesUnavailable,
      sourceType: "Control plane server kubeconfig",
    });
  }

  return credentials;
}

const SOURCE_FILES: SourceFilePreview[] = [
  {
    id: "agentic-config",
    fileName: "core/inventory/agentic-config.cfg",
    purpose: "Kubernetes deployment: component selection for the agentic stack",
    status: "referenced",
  },
  {
    id: "kuberay-config",
    fileName: "core/inventory/kuberay-config.yaml",
    purpose: "Kubernetes deployment: Ray cluster shape and KubeRay resources",
    status: "referenced",
  },
  {
    id: "hosts",
    fileName: "core/inventory/hosts.yaml",
    purpose: "Kubernetes deployment: target host and cluster inventory",
    status: "referenced",
  },
  {
    id: "docker-config",
    fileName: "docker/config.cfg",
    purpose: "Docker deployment: models and component selection",
    status: "referenced",
  },
];

export function createHttpConfigurationProvider(): ConfigurationService {
  return {
    async getConfigurationPreview(): Promise<ConfigurationPreview> {
      const snapshot = await getClusterSnapshot();

      return {
        readOnly: true,
        profile: {
          environmentName: runtimeConfig.app.environmentName,
          deploymentMode: getPlatformProfileLabel(),
          configurationSource:
            runtimeConfig.app.platformProfile === "docker"
              ? "Control plane environment file and HTTP probes"
              : snapshot.kubernetesUnavailable
                ? "Control plane environment file (cluster state unavailable)"
                : "Live cluster state",
          lastAppliedState: `Read at ${snapshot.capturedAt.toLocaleTimeString()}`,
        },
        components: buildComponents(snapshot),
        endpoints: ENDPOINTS.filter(shownOnPlatform),
        credentials: buildCredentials(snapshot),
        sourceFiles: SOURCE_FILES.filter(shownOnPlatform),
        installationNote: "Feature coming soon.",
      };
    },
  };
}
