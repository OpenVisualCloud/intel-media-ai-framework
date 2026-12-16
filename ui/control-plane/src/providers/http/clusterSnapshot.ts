// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { runtimeConfig } from "../../config/runtimeConfig";
import {
  NOT_CONFIGURED,
  probeReachability,
  proxyPath,
  toSourceError,
  type ReachabilityResult,
  type SourceError,
} from "./httpClient";
import {
  fetchLiteLlmHealth,
  fetchLiteLlmMcpServers,
  fetchLiteLlmModelIds,
  fetchLiteLlmModelModes,
  fetchLiteLlmReadiness,
  type LiteLlmHealth,
  type LiteLlmMcpServer,
  type LiteLlmReadiness,
} from "./liteLlmClient";
import {
  findWorkloads,
  getRayCluster,
  listPods,
  type PodState,
  type RayClusterState,
  type WorkloadState,
} from "./kubernetesClient";
import {
  COMPONENT_IDS,
  RAY_CLUSTER_LABEL,
  REACHABILITY_TARGETS,
  lookupFor,
  rayLookup,
  type ComponentId,
  type ReachabilityTarget,
  type WorkloadRef,
} from "./clusterCatalog";

/**
 * A single point-in-time reading of the platform.
 *
 * Pages ask several services for status at once, so all upstream calls are
 * gathered here and shared through a short-lived cache. Every field is
 * optional: a failed source yields `undefined`, which downstream code reports
 * as "unknown" rather than substituting an optimistic value.
 */
export interface ClusterSnapshot {
  capturedAt: Date;
  liteLlm: {
    /** False when no gateway URL is configured; nothing is requested then. */
    configured: boolean;
    readiness?: LiteLlmReadiness;
    health?: LiteLlmHealth;
    modelIds?: string[];
    /** Configured mode per model name; models without one are absent. */
    modelModes?: Map<string, string>;
    /** MCP servers registered in the gateway. */
    mcpServers?: LiteLlmMcpServer[];
    /** Why each gateway read failed, when it did. */
    errors: {
      readiness?: SourceError;
      health?: SourceError;
      models?: SourceError;
      mcp?: SourceError;
    };
  };
  /**
   * Workloads matched by each component's lookup. A component is absent when
   * its lookup could not be read; an empty list means nothing matched.
   */
  workloads: Map<ComponentId, WorkloadState[]>;
  ray: RayReading;
  reachability: Map<string, ReachabilityResult>;
  /**
   * True when the Kubernetes profile is active but the API could not be read.
   * Always false for the Docker profile, where no cluster API exists.
   */
  kubernetesUnavailable: boolean;
}

/**
 * The Ray cluster reading. `found: false` means the cluster API answered and
 * no RayCluster matched; a failed read leaves `cluster` undefined with
 * `found` unset.
 */
export interface RayReading {
  found?: boolean;
  cluster?: RayClusterState;
  pods?: PodState[];
}

function settled<T>(result: PromiseSettledResult<T>): T | undefined {
  return result.status === "fulfilled" ? result.value : undefined;
}

function failure(result: PromiseSettledResult<unknown>): SourceError | undefined {
  return result.status === "rejected" ? toSourceError(result.reason) : undefined;
}

const notRequested = () => Promise.reject(new Error("not requested"));

/** A target is probed only when it has a URL. */
function probeTarget(target: ReachabilityTarget): Promise<ReachabilityResult> {
  if (!runtimeConfig.integrations[target.urlKey]) {
    return Promise.resolve(NOT_CONFIGURED);
  }
  return probeReachability(proxyPath(target.segment, target.healthPath));
}

interface KubernetesReading {
  workloads: Map<ComponentId, WorkloadState[]>;
  ray: RayReading;
}

const EMPTY_READING: KubernetesReading = { workloads: new Map(), ray: {} };

async function readRay(): Promise<RayReading> {
  const { namespace, selector } = rayLookup();
  const cluster = await getRayCluster(namespace, selector);
  if (!cluster) return { found: false };

  const pods = await listPods(cluster.namespace, `${RAY_CLUSTER_LABEL}=${cluster.name}`).catch(() => undefined);
  return { found: true, cluster, pods };
}

/**
 * Read cluster state. Only called for the Kubernetes profile: a Docker
 * deployment has no API to ask, and every call would otherwise wait for the
 * request timeout before failing.
 *
 * Components sharing a lookup (same namespace and selector) share one query.
 */
async function readKubernetes(): Promise<KubernetesReading> {
  const queries = new Map<string, Promise<WorkloadState[]>>();
  const lookup = (ref: WorkloadRef) => {
    const id = `${ref.namespace}\n${ref.selector}`;
    let query = queries.get(id);
    if (!query) {
      query = findWorkloads(ref.namespace, ref.selector);
      queries.set(id, query);
    }
    return query;
  };

  const [ray, ...results] = await Promise.allSettled([readRay(), ...COMPONENT_IDS.map((id) => lookup(lookupFor(id)))]);

  const workloads = new Map<ComponentId, WorkloadState[]>();
  results.forEach((result, index) => {
    const value = settled(result as PromiseSettledResult<WorkloadState[]>);
    if (value) workloads.set(COMPONENT_IDS[index], value);
  });

  return {
    workloads,
    ray: settled(ray as PromiseSettledResult<RayReading>) ?? {},
  };
}

async function captureSnapshot(): Promise<ClusterSnapshot> {
  const readsKubernetes = runtimeConfig.app.platformProfile === "kubernetes";
  const gatewayConfigured = Boolean(runtimeConfig.integrations.litellmUrl);

  const [readiness, health, modelIds, modelModes, mcpServers, kubernetes, ...reachabilityResults] =
    await Promise.allSettled([
      gatewayConfigured ? fetchLiteLlmReadiness() : notRequested(),
      gatewayConfigured ? fetchLiteLlmHealth() : notRequested(),
      gatewayConfigured ? fetchLiteLlmModelIds() : notRequested(),
      gatewayConfigured ? fetchLiteLlmModelModes() : notRequested(),
      gatewayConfigured ? fetchLiteLlmMcpServers() : notRequested(),
      readsKubernetes ? readKubernetes() : Promise.resolve(EMPTY_READING),
      ...REACHABILITY_TARGETS.map(probeTarget),
    ]);

  const reachability = new Map<string, ReachabilityResult>();
  reachabilityResults.forEach((result, index) => {
    reachability.set(
      REACHABILITY_TARGETS[index].id,
      settled(result as PromiseSettledResult<ReachabilityResult>) ?? {
        reachable: false,
        error: "Probe failed",
      },
    );
  });

  const cluster: KubernetesReading = settled(kubernetes as PromiseSettledResult<KubernetesReading>) ?? EMPTY_READING;

  return {
    capturedAt: new Date(),
    liteLlm: {
      configured: gatewayConfigured,
      readiness: settled(readiness as PromiseSettledResult<LiteLlmReadiness>),
      health: settled(health as PromiseSettledResult<LiteLlmHealth>),
      modelIds: settled(modelIds as PromiseSettledResult<string[]>),
      modelModes: settled(modelModes as PromiseSettledResult<Map<string, string>>),
      mcpServers: settled(mcpServers as PromiseSettledResult<LiteLlmMcpServer[]>),
      errors: gatewayConfigured
        ? {
            readiness: failure(readiness),
            health: failure(health),
            models: failure(modelIds),
            mcp: failure(mcpServers),
          }
        : {},
    },
    workloads: cluster.workloads,
    ray: cluster.ray,
    reachability,
    kubernetesUnavailable: readsKubernetes && cluster.workloads.size === 0,
  };
}

let pending: Promise<ClusterSnapshot> | undefined;
let cached: ClusterSnapshot | undefined;

/**
 * Return a recent snapshot, fetching one only when the cache has expired.
 *
 * Concurrent callers share the in-flight request so that a page rendering
 * several sections triggers one round of upstream calls, not one per section.
 */
export function getClusterSnapshot(): Promise<ClusterSnapshot> {
  if (cached && Date.now() - cached.capturedAt.getTime() < runtimeConfig.api.snapshotTtlMs) {
    return Promise.resolve(cached);
  }
  if (pending) return pending;

  pending = captureSnapshot()
    .then((snapshot) => {
      cached = snapshot;
      return snapshot;
    })
    .finally(() => {
      pending = undefined;
    });

  return pending;
}

/** Workloads matched for a component, or undefined when they could not be read. */
export function componentWorkloads(snapshot: ClusterSnapshot, id: ComponentId): WorkloadState[] | undefined {
  return snapshot.workloads.get(id);
}
