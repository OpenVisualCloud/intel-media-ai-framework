import type { ModelService } from "../../services/serviceContracts";
import type { GatewaySummary, McpSummary, ModelCapability, ModelSummary } from "../../types/model";
import { runtimeConfig } from "../../config/runtimeConfig";
import { MCP_SERVERS } from "./clusterCatalog";
import { getClusterSnapshot } from "./clusterSnapshot";
import { modelCatalogProblem, readGateway, readProbeOnly } from "./componentStatus";
import { worstStatus } from "./deriveStatus";
import { deriveModelHealth, type LiteLlmEndpoint } from "./liteLlmClient";

/**
 * Live model catalogue.
 *
 * The gateway is the source of truth: `/v1/models` lists what callers can
 * request and `/health` reports the result of dialling each backend.
 */

function toCapability(modelId: string): ModelCapability {
  const id = modelId.toLowerCase();
  if (id.includes("router")) return "Router";
  if (id.includes("rerank")) return "Reranker";
  if (id.includes("embed") || id.includes("bge-")) return "Embedding";
  return "LLM";
}

/** Turn `BAAI/bge-base-en-v1.5` into `bge-base-en-v1.5` for display. */
function toDisplayName(modelId: string): string {
  const parts = modelId.split("/");
  return parts[parts.length - 1] || modelId;
}

function toSlug(modelId: string): string {
  return modelId
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
}

/** Derive the serving backend from the upstream URL the gateway routes to. */
function toBackend(endpoint: LiteLlmEndpoint | undefined): string {
  const apiBase = endpoint?.api_base ?? "";
  if (apiBase.includes("vllm")) return "vLLM";
  const provider = endpoint?.custom_llm_provider;
  if (provider === "hosted_vllm") return "vLLM";
  return provider ? provider : "Gateway routed";
}

export function createHttpModelProvider(): ModelService {
  return {
    async getGateway(): Promise<GatewaySummary> {
      const { status, summary } = readGateway(await getClusterSnapshot());
      return { status, summary };
    },

    async getModels(): Promise<ModelSummary[]> {
      const snapshot = await getClusterSnapshot();
      const { configured, modelIds, health } = snapshot.liteLlm;

      if (!configured) return [];
      // An unreadable list is an error, not an empty catalogue.
      if (!modelIds) throw new Error(modelCatalogProblem(snapshot));

      return modelIds.map((modelId) => {
        const verdict = deriveModelHealth(modelId, health);

        return {
          id: toSlug(modelId),
          name: toDisplayName(modelId),
          capability: toCapability(modelId),
          backend: toBackend(verdict.endpoint),
          status: verdict.status,
          note: verdict.note,
        };
      });
    },

    async getMcpSummary(): Promise<McpSummary> {
      const snapshot = await getClusterSnapshot();
      const servers = MCP_SERVERS.filter(({ urlKey }) => runtimeConfig.integrations[urlKey]).map(({ id, name }) => ({
        id,
        name,
        ...readProbeOnly(snapshot, id),
      }));

      return {
        status: servers.length ? worstStatus(...servers.map((server) => server.status)) : "not-configured",
        servers,
        managementSurface: "MCP servers",
        note: "Set IMF_MCP_SEARCH_URL or IMF_MCP_MEDIA_URL to check an MCP server. Tools are not listed.",
      };
    },
  };
}
