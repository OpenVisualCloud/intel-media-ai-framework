// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { IntegrationUrlKey } from "../types/integration";

/**
 * The single configuration boundary of the application.
 *
 * Configuration is read at runtime from `config.json`, which the serving layer
 * renders from the `IMF_*` environment variables named in
 * `config.allowlist.json`. The
 * same built assets can therefore be pointed at any environment without a
 * rebuild.
 *
 * `config.json` is public: it must never contain credentials. Secrets such as
 * the LiteLLM key stay on the server and are attached by the reverse proxy.
 *
 * `loadRuntimeConfig()` must complete before any other application module is
 * evaluated; `main.tsx` guarantees this by importing the app only afterwards.
 */

export type DataSourceMode = "simulated" | "live";
export type PlatformProfile = "docker" | "kubernetes";

/**
 * The profiles this release accepts. Docker Compose is the only deployment
 * offered, so "kubernetes" is refused at start-up even though its code paths
 * (cluster snapshot, /k8s reads, workload status) are kept for a later
 * release. Enabling it again means adding it here and setting
 * KUBERNETES_PROFILE_ENABLED in vite.proxy.ts, which serves /k8s and lists
 * the rest.
 */
const ENABLED_PLATFORM_PROFILES: readonly PlatformProfile[] = ["docker"];

export interface RuntimeConfig {
  app: {
    productName: string;
    environmentName: string;
    dataSourceMode: DataSourceMode;
    /** How the platform is deployed. Required in live mode; simulated mode defaults to Docker. */
    platformProfile: PlatformProfile;
  };
  api: {
    /** Base path for reverse-proxied integration endpoints. */
    basePath: string;
    /** Base path for the reverse-proxied Kubernetes API. */
    kubernetesBasePath: string;
    requestTimeoutMs: number;
    /** How long a cluster snapshot may be reused before it is refetched. */
    snapshotTtlMs: number;
  };
  integrations: Partial<Record<IntegrationUrlKey, string>>;
  /**
   * Per-component overrides of where cluster state is looked up, keyed by
   * component key (e.g. `FLOWISE` from `IMF_K8S_FLOWISE_SELECTOR`).
   */
  kubernetes: Record<string, KubernetesLookupOverride>;
}

export interface KubernetesLookupOverride {
  namespace?: string;
  selector?: string;
}

export class RuntimeConfigError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "RuntimeConfigError";
  }
}

type RawConfig = Record<string, unknown>;

function readString(raw: RawConfig, key: string, fallback: string): string {
  const value = raw[key];
  return typeof value === "string" && value.trim() !== "" ? value.trim() : fallback;
}

/** Missing or blank URLs resolve to undefined so actions can fail safely. */
/** Service URLs become links, so only absolute http(s) URLs are accepted. */
function readUrl(raw: RawConfig, key: string): string | undefined {
  const value = readString(raw, key, "");
  if (value === "") return undefined;
  let protocol = "";
  try {
    protocol = new URL(value).protocol;
  } catch {
    // Reported below.
  }
  if (protocol !== "http:" && protocol !== "https:") {
    throw new RuntimeConfigError(`${key} must be an absolute http:// or https:// URL, got "${value}".`);
  }
  return value.replace(/\/+$/, "");
}

function readNumber(raw: RawConfig, key: string, fallback: number): number {
  const parsed = Number(readString(raw, key, ""));
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

function readDataSourceMode(raw: RawConfig): DataSourceMode {
  const value = readString(raw, "IMF_DATA_SOURCE_MODE", "simulated").toLowerCase();
  if (value === "live" || value === "simulated") return value;
  throw new RuntimeConfigError(`IMF_DATA_SOURCE_MODE must be "live" or "simulated", got "${value}".`);
}

function readPlatformProfile(raw: RawConfig, mode: DataSourceMode): PlatformProfile {
  const value = readString(raw, "IMF_PLATFORM_PROFILE", "").toLowerCase();
  const enabled = ENABLED_PLATFORM_PROFILES.find((profile) => profile === value);
  if (enabled) return enabled;
  if (value === "" && mode === "simulated") return "docker";
  const choices = ENABLED_PLATFORM_PROFILES.map((profile) => `"${profile}"`).join(" or ");
  if (value === "kubernetes") {
    throw new RuntimeConfigError(
      "IMF_PLATFORM_PROFILE=kubernetes is not supported in this release: " +
        `Docker Compose is the only deployment. Set it to ${choices}.`,
    );
  }
  throw new RuntimeConfigError(
    value === ""
      ? `IMF_PLATFORM_PROFILE is required in live mode. Set it to ${choices}.`
      : `IMF_PLATFORM_PROFILE must be ${choices}, got "${value}".`,
  );
}

const NAMESPACE_NAME = /^(\*|[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?)$/;
const KUBERNETES_OVERRIDE = /^IMF_K8S_([A-Z0-9_]+)_(NAMESPACE|SELECTOR)$/;

function readKubernetesOverrides(raw: RawConfig): Record<string, KubernetesLookupOverride> {
  const overrides: Record<string, KubernetesLookupOverride> = {};
  for (const key of Object.keys(raw)) {
    const match = KUBERNETES_OVERRIDE.exec(key);
    const setting = readString(raw, key, "");
    if (!match || setting === "") continue;
    const [, component, field] = match;
    if (field === "NAMESPACE" && !NAMESPACE_NAME.test(setting)) {
      throw new RuntimeConfigError(`${key} must be a Kubernetes namespace name or "*", got "${setting}".`);
    }
    overrides[component] ??= {};
    overrides[component][field === "NAMESPACE" ? "namespace" : "selector"] = setting;
  }
  return overrides;
}

/** Proxy paths live under the build-time base so sub-path hosting keeps working. */
const BASE_URL = import.meta.env.BASE_URL.replace(/\/+$/, "");

/** Client-side routes are relative to the build-time base path. */
export const ROUTER_BASENAME = BASE_URL || "/";

export function parseRuntimeConfig(raw: RawConfig): RuntimeConfig {
  const dataSourceMode = readDataSourceMode(raw);

  return Object.freeze({
    app: {
      productName: readString(raw, "IMF_PRODUCT_NAME", "Control Plane"),
      environmentName: readString(raw, "IMF_ENVIRONMENT_NAME", "Development"),
      dataSourceMode,
      platformProfile: readPlatformProfile(raw, dataSourceMode),
    },
    api: {
      basePath: `${BASE_URL}/proxy`,
      kubernetesBasePath: `${BASE_URL}/k8s`,
      requestTimeoutMs: readNumber(raw, "IMF_REQUEST_TIMEOUT_MS", 20000),
      snapshotTtlMs: readNumber(raw, "IMF_SNAPSHOT_TTL_MS", 10000),
    },
    integrations: {
      litellmUrl: readUrl(raw, "IMF_LITELLM_URL"),
      flowiseUrl: readUrl(raw, "IMF_FLOWISE_URL"),
      langflowUrl: readUrl(raw, "IMF_LANGFLOW_URL"),
      rayDashboardUrl: readUrl(raw, "IMF_RAY_DASHBOARD_URL"),
      grafanaUrl: readUrl(raw, "IMF_GRAFANA_URL"),
      langfuseUrl: readUrl(raw, "IMF_LANGFUSE_URL"),
      kubernetesDashboardUrl: readUrl(raw, "IMF_KUBERNETES_DASHBOARD_URL"),
      pgAdminUrl: readUrl(raw, "IMF_PGADMIN_URL"),
      mcpSearchUrl: readUrl(raw, "IMF_MCP_SEARCH_URL"),
      mcpMediaUrl: readUrl(raw, "IMF_MCP_MEDIA_URL"),
      mcpCurationUrl: readUrl(raw, "IMF_MCP_CURATION_URL"),
    },
    kubernetes: readKubernetesOverrides(raw),
  });
}

/**
 * The resolved configuration. Assigned once by `loadRuntimeConfig()`; ES module
 * live bindings make the value visible to every importer afterwards.
 */
export let runtimeConfig: RuntimeConfig;

export async function loadRuntimeConfig(): Promise<RuntimeConfig> {
  let raw: unknown;
  try {
    const response = await fetch(`${BASE_URL}/config.json`, {
      cache: "no-store",
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    raw = await response.json();
  } catch (cause) {
    const reason = cause instanceof Error ? cause.message : String(cause);
    throw new RuntimeConfigError(`The runtime configuration (config.json) could not be loaded: ${reason}.`);
  }

  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    throw new RuntimeConfigError("config.json must contain a JSON object.");
  }

  runtimeConfig = parseRuntimeConfig(raw as RawConfig);
  return runtimeConfig;
}

export function getIntegrationUrl(key?: IntegrationUrlKey): string | undefined {
  if (!key) return undefined;
  return runtimeConfig.integrations[key];
}

export function getDataSourceLabel(): string {
  return runtimeConfig.app.dataSourceMode === "live" ? "Live data" : "Simulated data";
}

export function getPlatformProfileLabel(): string {
  switch (runtimeConfig.app.platformProfile) {
    case "docker":
      return "Docker Compose";
    case "kubernetes":
      return "Kubernetes";
  }
}
