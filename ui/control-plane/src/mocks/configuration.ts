// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type {
  ComponentEnablement,
  CredentialReference,
  IntegrationEndpoint,
  SourceFilePreview,
} from "../types/configuration";

/** Editable development baseline. Only mock providers may import this file. */
export const mockComponentEnablement: ComponentEnablement[] = [
  { id: "litellm", name: "LiteLLM", state: "enabled" },
  { id: "flowise", name: "Flowise", state: "enabled" },
  {
    id: "langflow",
    name: "Langflow",
    state: "external",
    note: "External designer managed outside the Intel Media AI Framework deployment",
  },
  { id: "ray", name: "Ray", state: "enabled" },
  { id: "grafana", name: "Grafana", state: "enabled" },
  { id: "langfuse", name: "Langfuse", state: "enabled" },
  {
    id: "kubernetes-dashboard",
    name: "Kubernetes Dashboard",
    state: "unavailable",
    note: "Destination configured but currently unavailable",
  },
  {
    id: "postgresql",
    name: "PostgreSQL / pgvector",
    state: "enabled",
    note: "Feature coming soon.",
  },
  { id: "redis", name: "Redis", state: "enabled" },
  { id: "pgadmin", name: "pgAdmin", state: "not-configured" },
  { id: "mcp-server", name: "MCP Server", state: "not-configured" },
];

export const mockIntegrationEndpoints: IntegrationEndpoint[] = [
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
];

/** References only. Never any secret value. */
export const mockCredentialReferences: CredentialReference[] = [
  {
    id: "grafana",
    service: "Grafana",
    configured: true,
    sourceType: "Environment file",
  },
  {
    id: "litellm",
    service: "LiteLLM",
    configured: true,
    sourceType: "Environment file",
  },
  {
    id: "langfuse",
    service: "Langfuse",
    configured: true,
    sourceType: "Environment file",
  },
  {
    id: "postgresql",
    service: "PostgreSQL",
    configured: true,
    sourceType: "Environment file",
  },
  {
    id: "pgadmin",
    service: "pgAdmin",
    configured: false,
    sourceType: "Not configured",
  },
];

export const mockSourceFiles: SourceFilePreview[] = [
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

export const mockDeploymentMode = "Docker Compose";
export const mockConfigurationSource = "Repository configuration files";
export const mockInstallationNote = "Feature coming soon.";
