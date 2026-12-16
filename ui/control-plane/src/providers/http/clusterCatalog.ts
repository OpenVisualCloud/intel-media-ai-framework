// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { runtimeConfig } from "../../config/runtimeConfig";
import type { IntegrationUrlKey } from "../../types/integration";

/**
 * Where the cluster state of each Intel Media AI Framework component is looked up.
 *
 * This is deployment configuration, not status: it records where to look,
 * while every reported state is read live from the cluster or the gateway.
 *
 * Components are found by label selector rather than by object name, so the
 * lookup survives Helm release renames. Each default can be replaced per
 * deployment with `IMF_K8S_<KEY>_NAMESPACE` and `IMF_K8S_<KEY>_SELECTOR`.
 * A namespace of `*` searches all namespaces.
 */

export interface WorkloadRef {
  /** Override key, e.g. `FLOWISE` for `IMF_K8S_FLOWISE_SELECTOR`. */
  key: string;
  namespace: string;
  /** Kubernetes label selector, e.g. `app.kubernetes.io/name=flowise`. */
  selector: string;
}

export const ALL_NAMESPACES = "*";

/**
 * Defaults match the labels the Enterprise Agent Toolkit charts produce
 * (core/helm-charts, core/playbooks, plugins/agenticai). Several toolkit
 * charts use legacy `app=` labels rather than `app.kubernetes.io/name`, and
 * shared subcharts (postgresql, redis) are told apart by release instance.
 */
const DEFAULT_LOOKUPS = {
  litellm: {
    key: "LITELLM",
    namespace: "genai-gateway",
    selector: "app=litellm",
  },
  langfuse: {
    key: "LANGFUSE",
    namespace: "genai-gateway",
    selector: "app.kubernetes.io/name=genai-gateway-trace",
  },
  flowise: {
    key: "FLOWISE",
    namespace: "flowise",
    selector: "app.kubernetes.io/instance=flowise,app.kubernetes.io/component in (flowise,worker)",
  },
  grafana: {
    key: "GRAFANA",
    namespace: "observability",
    selector: "app.kubernetes.io/name=grafana",
  },
  prometheus: {
    key: "PROMETHEUS",
    namespace: "observability",
    selector: "app.kubernetes.io/name=prometheus",
  },
  alertmanager: {
    key: "ALERTMANAGER",
    namespace: "observability",
    selector: "app.kubernetes.io/name=alertmanager",
  },
  loki: {
    key: "LOKI",
    namespace: "observability",
    selector: "app.kubernetes.io/name=loki,app.kubernetes.io/component in (write,read,backend)",
  },
  otelCollector: {
    key: "OTEL_COLLECTOR",
    namespace: "observability",
    selector: "app.kubernetes.io/name=otelcol-logs",
  },
  minio: {
    key: "MINIO",
    namespace: "observability",
    selector: "app=minio,release=logs-stack",
  },
  kubeRayOperator: {
    key: "KUBERAY_OPERATOR",
    namespace: "ray-system",
    selector: "app.kubernetes.io/name=kuberay-operator",
  },
  pgvector: {
    key: "PGVECTOR",
    namespace: "pgvector",
    selector: "app.kubernetes.io/name=pgvector",
  },
  redis: {
    key: "REDIS",
    namespace: "redis",
    selector: "app=redis-stack-server",
  },
  flowiseStorage: {
    key: "FLOWISE_STORAGE",
    namespace: "flowise",
    selector: "app.kubernetes.io/instance=flowise,app.kubernetes.io/name in (postgresql,redis)",
  },
  litellmStorage: {
    key: "LITELLM_STORAGE",
    namespace: "genai-gateway",
    selector: "app.kubernetes.io/instance=genai-gateway,app.kubernetes.io/name in (postgresql,redis)",
  },
  kubernetesDashboard: {
    key: "KUBERNETES_DASHBOARD",
    namespace: "kube-system",
    selector: "k8s-app=kubernetes-dashboard",
  },
} as const satisfies Record<string, WorkloadRef>;

export type ComponentId = keyof typeof DEFAULT_LOOKUPS;

/** Where to find a component, with any deployment override applied. */
export function lookupFor(id: ComponentId): WorkloadRef {
  const defaults = DEFAULT_LOOKUPS[id];
  const override = runtimeConfig.kubernetes[defaults.key] ?? {};
  return {
    key: defaults.key,
    namespace: override.namespace ?? defaults.namespace,
    selector: override.selector ?? defaults.selector,
  };
}

export const COMPONENT_IDS = Object.keys(DEFAULT_LOOKUPS) as ComponentId[];

/**
 * The Ray cluster is a KubeRay `RayCluster` resource. By default any
 * RayCluster in the namespace is used; a selector narrows the choice.
 */
export function rayLookup(): { namespace: string; selector?: string } {
  const override = runtimeConfig.kubernetes.RAY ?? {};
  return {
    namespace: override.namespace ?? "ray-system",
    selector: override.selector,
  };
}

/**
 * MCP servers this repo ships. LiteLLM is the live list (servers registered
 * there, by `litellmName`); the URL adds a direct `/health` probe, used when
 * LiteLLM cannot report the server.
 */
export const MCP_SERVERS: {
  id: string;
  name: string;
  litellmName: string;
  urlKey: IntegrationUrlKey;
}[] = [
  { id: "mcp-search", name: "Video Curation Search", litellmName: "video_curation_search", urlKey: "mcpSearchUrl" },
  { id: "mcp-media", name: "Media Processing", litellmName: "media_processing", urlKey: "mcpMediaUrl" },
  { id: "mcp-curation", name: "Media Curation", litellmName: "media_curation", urlKey: "mcpCurationUrl" },
];

export interface ReachabilityTarget {
  id: string;
  /** Proxy segment configured in the dev server or the production gateway. */
  segment: string;
  /** Path probed for a response. Must be on the proxy allowlist. */
  healthPath: string;
  /** The service URL. When blank the target is not probed at all. */
  urlKey: IntegrationUrlKey;
}

/**
 * Destinations checked by an HTTP request through the proxy.
 *
 * Under the Docker profile this is the only runtime signal available for these
 * services. Under the Kubernetes profile it complements workload state: the
 * workload answers "is it running", the probe answers "can it be reached".
 */
export const REACHABILITY_TARGETS: ReachabilityTarget[] = [
  { id: "flowise", segment: "flowise", healthPath: "/", urlKey: "flowiseUrl" },
  {
    id: "langfuse",
    segment: "langfuse",
    healthPath: "/api/public/health",
    urlKey: "langfuseUrl",
  },
  {
    id: "grafana",
    segment: "grafana",
    healthPath: "/api/health",
    urlKey: "grafanaUrl",
  },
  {
    id: "langflow",
    segment: "langflow",
    healthPath: "/health",
    urlKey: "langflowUrl",
  },
  {
    id: "ray",
    segment: "ray",
    healthPath: "/api/version",
    urlKey: "rayDashboardUrl",
  },
  {
    id: "kubernetes-dashboard",
    segment: "dashboard",
    healthPath: "/",
    urlKey: "kubernetesDashboardUrl",
  },
  {
    id: "pgadmin",
    segment: "pgadmin",
    healthPath: "/misc/ping",
    urlKey: "pgAdminUrl",
  },
  ...MCP_SERVERS.map(({ id, urlKey }) => ({
    id,
    segment: id,
    healthPath: "/health",
    urlKey,
  })),
];

/** Labels KubeRay applies to every pod of a cluster. */
export const RAY_CLUSTER_LABEL = "ray.io/cluster";
export const RAY_NODE_TYPE_LABEL = "ray.io/node-type";
