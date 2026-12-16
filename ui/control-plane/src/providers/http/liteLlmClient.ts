// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { ServiceStatus } from "../../types/status";
import { fetchJson, proxyPath } from "./httpClient";

/**
 * LiteLLM gateway client.
 *
 * LiteLLM already performs real health checks against every configured model
 * backend, so the UI consumes that result rather than reimplementing it.
 */

export interface LiteLlmEndpoint {
  model?: string;
  api_base?: string;
  custom_llm_provider?: string;
  error?: string;
}

export interface LiteLlmHealth {
  healthy_endpoints: LiteLlmEndpoint[];
  unhealthy_endpoints: LiteLlmEndpoint[];
  healthy_count?: number;
  unhealthy_count?: number;
}

export interface LiteLlmReadiness {
  status?: string;
  db?: string;
  litellm_version?: string;
}

interface LiteLlmModelList {
  data: { id: string }[];
}

/** LiteLLM's MCP registry, as projected by the proxy. */
export interface LiteLlmMcpServer {
  server_id: string;
  server_name: string;
  alias?: string | null;
  /** From /v1/mcp/server/health: "healthy", "unhealthy" or "unknown". */
  health?: string;
  /** Tools LiteLLM lists for the server; undefined when the list failed. */
  toolCount?: number;
}

// The gateway credential is never present in the browser. The reverse proxy
// attaches it server side to the few read-only paths it forwards.

export function fetchLiteLlmReadiness(): Promise<LiteLlmReadiness> {
  return fetchJson<LiteLlmReadiness>(proxyPath("litellm", "/health/readiness"));
}

export function fetchLiteLlmHealth(): Promise<LiteLlmHealth> {
  return fetchJson<LiteLlmHealth>(proxyPath("litellm", "/health"));
}

export async function fetchLiteLlmModelIds(): Promise<string[]> {
  const result = await fetchJson<LiteLlmModelList>(proxyPath("litellm", "/v1/models"));
  return result.data.map((entry) => entry.id);
}

/** Model name to its configured mode (chat, embedding, rerank, audio_transcription...). */
export async function fetchLiteLlmModelModes(): Promise<Map<string, string>> {
  const result = await fetchJson<{ data: { model_name?: string; model_info?: { mode?: string | null } }[] }>(
    proxyPath("litellm", "/v1/model/info"),
  );
  const modes = new Map<string, string>();
  for (const { model_name, model_info } of result.data) {
    if (model_name && model_info?.mode && !modes.has(model_name)) modes.set(model_name, model_info.mode);
  }
  return modes;
}

/**
 * MCP servers registered in LiteLLM, with health and tool counts. The server
 * list must be readable; health and tools only refine it.
 */
export async function fetchLiteLlmMcpServers(): Promise<LiteLlmMcpServer[]> {
  const [servers, health, tools] = await Promise.all([
    fetchJson<LiteLlmMcpServer[]>(proxyPath("litellm", "/v1/mcp/server")),
    fetchJson<{ server_id: string; status?: string }[]>(proxyPath("litellm", "/v1/mcp/server/health")).catch(
      () => undefined,
    ),
    fetchJson<{ tools: { name: string }[] }>(proxyPath("litellm", "/v1/mcp/tools")).catch(() => undefined),
  ]);
  return servers.map((server) => ({
    ...server,
    health: health?.find((entry) => entry.server_id === server.server_id)?.status,
    // LiteLLM names tools `<server_name>-<tool>`; server names cannot contain "-".
    toolCount: tools?.tools.filter((tool) => tool.name.startsWith(`${server.server_name}-`)).length,
  }));
}

/**
 * Match a public model id against a health entry.
 *
 * `/v1/models` reports the public alias (`BAAI/bge-base-en-v1.5`) while
 * `/health` reports the routed name including its provider prefix
 * (`hosted_vllm/BAAI/bge-base-en-v1.5`), so the comparison is suffix based.
 */
export function matchesModelId(entry: LiteLlmEndpoint, modelId: string) {
  const routed = entry.model ?? "";
  return routed === modelId || routed.endsWith(`/${modelId}`);
}

export interface ModelHealthVerdict {
  status: ServiceStatus;
  note?: string;
  endpoint?: LiteLlmEndpoint;
}

/**
 * Router aliases have no backend of their own, and LiteLLM's health check
 * rejects them with "Unmapped LLM provider" instead of testing them. That is a
 * limitation of the check, not an outage, so the result is reported as unknown
 * rather than as a failure.
 */
function isUncheckableRouter(entry: LiteLlmEndpoint): boolean {
  return entry.custom_llm_provider === "auto_router" || (entry.error ?? "").includes("Unmapped LLM provider");
}

/** Decide a single model's status from the gateway health report. */
export function deriveModelHealth(modelId: string, health: LiteLlmHealth | undefined): ModelHealthVerdict {
  if (!health) {
    return {
      status: "unknown",
      note: "The gateway health check could not be read.",
    };
  }

  const healthy = health.healthy_endpoints.find((entry) => matchesModelId(entry, modelId));
  if (healthy) return { status: "ready", endpoint: healthy };

  const unhealthy = health.unhealthy_endpoints.find((entry) => matchesModelId(entry, modelId));
  if (unhealthy) {
    if (isUncheckableRouter(unhealthy)) {
      return {
        status: "unknown",
        note: "Routing alias. The gateway cannot health check routers, so backend state is reported by the target models instead.",
        endpoint: unhealthy,
      };
    }
    return {
      status: "unavailable",
      note:
        unhealthy.error?.split("\n")[0]?.slice(0, 200) ?? "Listed by the gateway without a reachable serving backend.",
      endpoint: unhealthy,
    };
  }

  return {
    status: "unknown",
    note: "Listed by the gateway but absent from its health report.",
  };
}
