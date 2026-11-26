import { runtimeConfig } from "../../config/runtimeConfig";
import type { ServiceStatus } from "../../types/status";
import { MCP_SERVERS, type ComponentId } from "./clusterCatalog";
import type { ClusterSnapshot } from "./clusterSnapshot";
import {
  combinedStatus,
  describeReachability,
  describeWorkloads,
  statusFromReachability,
  statusFromWorkloads,
} from "./deriveStatus";
import type { SourceError } from "./httpClient";
import { deriveModelHealth } from "./liteLlmClient";

/**
 * Per-component readings shared by every live provider.
 *
 * Each component's status and summary are decided here once, so that the
 * Overview, domain pages and Configuration preview can never disagree about
 * the same service.
 */

export interface ComponentReading {
  status: ServiceStatus;
  summary: string;
  details?: string;
}

const isDocker = () => runtimeConfig.app.platformProfile === "docker";

/**
 * Hidden, not removed: components the Docker install does not deploy. They are
 * Kubernetes-only, optional toolkit add-ons (Flowise, Langfuse), or Redis, which
 * runs but no Intel Media AI Framework component uses. Their code stays; the Kubernetes profile shows
 * them all. To show one under Docker again, delete its id here.
 */
const HIDDEN_UNDER_DOCKER = new Set([
  "flowise",
  "flowise-storage",
  "langfuse",
  "grafana",
  "ray",
  "ray-cluster",
  "kubernetes-dashboard",
  "redis",
  "shared-redis",
  "agentic-config",
  "kuberay-config",
  "hosts",
]);

export const shownOnPlatform = ({ id }: { id: string }) => !(isDocker() && HIDDEN_UNDER_DOCKER.has(id));

/** Services that run as workloads and are also reachable over HTTP. */
const PROBED_SERVICES = {
  flowise: { workloads: "flowise", probe: "flowise" },
  grafana: { workloads: "grafana", probe: "grafana" },
  langfuse: { workloads: "langfuse", probe: "langfuse" },
  "kubernetes-dashboard": {
    workloads: "kubernetesDashboard",
    probe: "kubernetes-dashboard",
  },
} as const satisfies Record<string, { workloads: ComponentId; probe: string }>;

export type ProbedServiceId = keyof typeof PROBED_SERVICES;

export function readProbedService(snapshot: ClusterSnapshot, id: ProbedServiceId): ComponentReading {
  const { workloads, probe } = PROBED_SERVICES[id];
  const result = snapshot.reachability.get(probe);
  const status = combinedStatus(statusFromWorkloads(snapshot, workloads), statusFromReachability(result));

  if (isDocker()) return { status, summary: describeReachability(result) };
  return {
    status,
    summary: describeWorkloads(snapshot, workloads),
    details: describeReachability(result),
  };
}

/** Components that only cluster workload state can describe. */
export function readWorkloadComponent(snapshot: ClusterSnapshot, id: ComponentId): ComponentReading {
  return {
    status: statusFromWorkloads(snapshot, id),
    summary: describeWorkloads(snapshot, id),
  };
}

/**
 * Databases and caches speak TCP, not HTTP. Under the Docker profile the
 * shared PostgreSQL is read through LiteLLM's readiness check (LiteLLM keeps
 * its state there); anything else cannot be checked and says so.
 */
export function readDataService(snapshot: ClusterSnapshot, id: ComponentId): ComponentReading {
  if (isDocker()) {
    if (id === "pgvector" || id === "litellmStorage") return readPostgresViaGateway(snapshot);
    if (id === "redis") {
      return {
        status: "unknown",
        summary:
          "Running for the toolkit (LiteLLM starts only after it), but not used by any Intel Media AI Framework component. Not checked: the control plane probes HTTP endpoints only.",
      };
    }
    return {
      status: "unknown",
      summary:
        "Not checked under the Docker profile: this is a TCP service, and the control plane probes HTTP endpoints only.",
    };
  }
  return readWorkloadComponent(snapshot, id);
}

function readPostgresViaGateway(snapshot: ClusterSnapshot): ComponentReading {
  const { configured, readiness, errors } = snapshot.liteLlm;
  if (!configured) {
    return {
      status: "unknown",
      summary: "Not checked: the status comes from the LiteLLM gateway, and no gateway URL is configured.",
    };
  }
  if (!readiness) {
    return {
      status: "unknown",
      summary: `Not checked: LiteLLM's readiness check failed (${explainGatewayError(errors.readiness)}).`,
    };
  }
  if (readiness.db === "connected") {
    return { status: "ready", summary: "LiteLLM reports its database connection as connected." };
  }
  return {
    status: "unavailable",
    summary: `LiteLLM reports its database connection as "${readiness.db ?? "missing"}".`,
  };
}

/** Destinations known only through their URL, such as pgAdmin. */
export function readProbeOnly(snapshot: ClusterSnapshot, probeId: string): ComponentReading {
  const result = snapshot.reachability.get(probeId);
  return {
    status: statusFromReachability(result),
    summary: describeReachability(result),
  };
}

export interface McpServerReading extends ComponentReading {
  id: string;
  name: string;
  toolCount?: number;
}

/**
 * MCP servers: those registered in LiteLLM (the path agents use), plus any
 * shipped server with a URL that LiteLLM does not list. LiteLLM's health check
 * decides the status; the direct /health probe is the fallback.
 */
export function readMcpServers(snapshot: ClusterSnapshot): McpServerReading[] {
  const { configured, mcpServers, errors } = snapshot.liteLlm;
  const probe = (id: string, urlKey: (typeof MCP_SERVERS)[number]["urlKey"]) =>
    runtimeConfig.integrations[urlKey] ? readProbeOnly(snapshot, id) : undefined;

  const readings: McpServerReading[] = (mcpServers ?? []).map((server) => {
    const known = MCP_SERVERS.find((entry) => entry.litellmName === server.server_name);
    const direct = known && probe(known.id, known.urlKey);
    const reading: ComponentReading =
      server.health === "healthy"
        ? { status: "ready", summary: "Healthy, checked through LiteLLM" }
        : server.health === "unhealthy"
          ? { status: "unavailable", summary: "LiteLLM health check failed" }
          : (direct ?? { status: "unknown", summary: "LiteLLM could not report its health" });
    return {
      id: known?.id ?? `mcp-${server.server_name}`,
      name: known?.name ?? (server.alias || server.server_name),
      toolCount: server.toolCount,
      ...reading,
      details: direct ? `Direct check: ${direct.summary}` : undefined,
    };
  });

  for (const known of MCP_SERVERS) {
    const direct = probe(known.id, known.urlKey);
    if (!direct || readings.some((reading) => reading.id === known.id)) continue;
    readings.push({
      id: known.id,
      name: known.name,
      ...direct,
      details: mcpServers
        ? "Not registered in LiteLLM"
        : configured
          ? `LiteLLM's MCP list could not be read (${explainGatewayError(errors.mcp)})`
          : undefined,
    });
  }
  return readings;
}

/**
 * Langflow is not part of the Intel Media AI Framework deployment, so a configured Langflow is
 * External whatever the probe says; the probe only refines the summary.
 */
export function langflowStatus(): ServiceStatus {
  return runtimeConfig.integrations.langflowUrl ? "external" : "not-configured";
}

/** Explain a failed gateway read in terms an operator can act on. */
export function explainGatewayError(error?: SourceError): string {
  if (!error) return "no response";
  if (error.status === 401 || error.status === 403) {
    return `the gateway rejected the request (HTTP ${error.status}); check IMF_LITELLM_API_KEY`;
  }
  if (error.status) return `the gateway answered HTTP ${error.status}`;
  return error.message.charAt(0).toLowerCase() + error.message.slice(1);
}

/** LiteLLM gateway readiness, combined with its workload under Kubernetes. */
export function readGateway(snapshot: ClusterSnapshot): ComponentReading {
  const { configured, readiness, errors } = snapshot.liteLlm;
  const workload = statusFromWorkloads(snapshot, "litellm");

  if (!configured) {
    return {
      status: combinedStatus(workload, "not-configured"),
      summary: "No gateway URL configured",
    };
  }
  if (!readiness) {
    return {
      status: combinedStatus(workload, "unavailable"),
      summary: `Gateway readiness could not be read: ${explainGatewayError(errors.readiness)}`,
      details: gatewayDetails(snapshot),
    };
  }

  return {
    status: combinedStatus(workload, readiness.status === "healthy" ? "ready" : "degraded"),
    summary: `Gateway ${readiness.status ?? "state unknown"}, database ${readiness.db ?? "state unknown"}`,
    details: gatewayDetails(snapshot, readiness.litellm_version),
  };
}

function gatewayDetails(snapshot: ClusterSnapshot, version?: string): string | undefined {
  const parts = [
    isDocker() ? undefined : `Workloads: ${describeWorkloads(snapshot, "litellm")}`,
    version ? `LiteLLM version ${version}` : undefined,
  ].filter(Boolean);
  return parts.length > 0 ? parts.join(". ") : undefined;
}

/**
 * Why no model list or model health is available, or undefined when both were
 * read. Used wherever a missing catalogue must be explained rather than shown
 * as empty.
 */
export function modelCatalogProblem(snapshot: ClusterSnapshot): string | undefined {
  const { configured, health, modelIds, errors } = snapshot.liteLlm;
  if (!configured) return "No gateway URL is configured.";
  if (!modelIds) {
    return `The gateway model list could not be read: ${explainGatewayError(errors.models)}.`;
  }
  if (!health) {
    return `The gateway health check could not be read: ${explainGatewayError(errors.health)}.`;
  }
  return undefined;
}

/** One-line model backend summary for the LiteLLM card. */
export function describeModelBackends(snapshot: ClusterSnapshot): string {
  const problem = modelCatalogProblem(snapshot);
  if (problem) return problem;

  const { health, modelIds = [] } = snapshot.liteLlm;
  // Counted from derived verdicts so that models the gateway cannot check are
  // not reported as failures.
  let ready = 0;
  let unavailable = 0;
  for (const modelId of modelIds) {
    const { status } = deriveModelHealth(modelId, health);
    if (status === "ready") ready += 1;
    if (status === "unavailable") unavailable += 1;
  }

  return unavailable === 0
    ? `${ready} model backends operational`
    : `${ready} model backends operational, ${unavailable} unavailable`;
}

/**
 * Ray status. Under Kubernetes the RayCluster resource is authoritative; the
 * dashboard probe refines it. Under Docker the dashboard probe is the only
 * signal, so head and worker state cannot be known.
 */
export function readRay(snapshot: ClusterSnapshot): ComponentReading {
  const probe = snapshot.reachability.get("ray");
  const probeStatus = statusFromReachability(probe);
  const { found, cluster } = snapshot.ray;

  if (isDocker()) {
    return {
      status: probeStatus,
      summary: `Dashboard: ${describeReachability(probe)}`,
    };
  }
  if (found === false) {
    return {
      status: combinedStatus("not-configured", probeStatus),
      summary: "No RayCluster found",
      details: `Dashboard: ${describeReachability(probe)}`,
    };
  }
  if (!cluster) {
    return {
      status: combinedStatus("unknown", probeStatus),
      summary: "Ray cluster state unavailable",
    };
  }

  let clusterStatus: ServiceStatus;
  let summary: string;
  if (!cluster.headPodReady) {
    clusterStatus = "unavailable";
    summary = "Head node not ready";
  } else if (cluster.readyWorkers === 0) {
    // A head without workers coordinates but cannot distribute work.
    clusterStatus = "degraded";
    summary =
      cluster.maxWorkers === 0
        ? "Head node available, worker group scaled to zero"
        : "Head node available, no workers running";
  } else {
    clusterStatus = "ready";
    summary = `Head node available, ${cluster.readyWorkers} worker(s) running`;
  }

  return {
    status: combinedStatus(clusterStatus, probeStatus),
    summary,
    details: `Worker group bounds ${cluster.minWorkers}-${cluster.maxWorkers}, reported state "${cluster.state ?? "unknown"}"`,
  };
}
