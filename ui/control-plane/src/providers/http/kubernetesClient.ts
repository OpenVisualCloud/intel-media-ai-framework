// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { ALL_NAMESPACES } from "./clusterCatalog";
import { fetchJson, kubernetesPath } from "./httpClient";

/**
 * Read-only Kubernetes API client.
 *
 * Only list operations are used. The UI never mutates cluster state.
 */

export interface PodState {
  name: string;
  phase: string;
  labels: Record<string, string>;
}

export interface RayClusterState {
  name: string;
  namespace: string;
  state?: string;
  headPodReady: boolean;
  desiredWorkers: number;
  readyWorkers: number;
  minWorkers: number;
  maxWorkers: number;
}

interface WorkloadList {
  items: {
    metadata?: { name?: string; namespace?: string };
    spec?: { replicas?: number };
    status?: {
      readyReplicas?: number;
      numberReady?: number;
      desiredNumberScheduled?: number;
    };
  }[];
}

interface PodList {
  items: {
    metadata?: { name?: string; labels?: Record<string, string> };
    status?: { phase?: string };
  }[];
}

interface RayClusterList {
  items: {
    metadata?: { name?: string; namespace?: string };
    spec?: {
      workerGroupSpecs?: {
        replicas?: number;
        minReplicas?: number;
        maxReplicas?: number;
      }[];
    };
    status?: {
      state?: string;
      desiredWorkerReplicas?: number;
      readyWorkerReplicas?: number;
      availableWorkerReplicas?: number;
      conditions?: { type?: string; status?: string }[];
    };
  }[];
}

export interface WorkloadState {
  namespace: string;
  name: string;
  kind: "Deployment" | "StatefulSet" | "DaemonSet";
  desired: number;
  ready: number;
}

/** A list path in one namespace, or across all namespaces for `*`. */
function listPath(group: string, namespace: string, resource: string, selector?: string): string {
  const scope = namespace === ALL_NAMESPACES ? "" : `/namespaces/${namespace}`;
  const query = selector ? `?labelSelector=${encodeURIComponent(selector)}` : "";
  return kubernetesPath(`${group}${scope}/${resource}${query}`);
}

const WORKLOAD_RESOURCES = [
  ["deployments", "Deployment"],
  ["statefulsets", "StatefulSet"],
  ["daemonsets", "DaemonSet"],
] as const;

async function listWorkloads(
  namespace: string,
  selector: string,
  resource: (typeof WORKLOAD_RESOURCES)[number][0],
  kind: WorkloadState["kind"],
): Promise<WorkloadState[]> {
  const result = await fetchJson<WorkloadList>(listPath("/apis/apps/v1", namespace, resource, selector));
  return result.items.map((item) => ({
    namespace: item.metadata?.namespace ?? namespace,
    name: item.metadata?.name ?? "unknown",
    kind,
    desired: resource === "daemonsets" ? (item.status?.desiredNumberScheduled ?? 0) : (item.spec?.replicas ?? 0),
    ready: resource === "daemonsets" ? (item.status?.numberReady ?? 0) : (item.status?.readyReplicas ?? 0),
  }));
}

/** Every Deployment, StatefulSet and DaemonSet matching a label selector. */
export async function findWorkloads(namespace: string, selector: string): Promise<WorkloadState[]> {
  const lists = await Promise.all(
    WORKLOAD_RESOURCES.map(([resource, kind]) => listWorkloads(namespace, selector, resource, kind)),
  );
  return lists.flat();
}

export async function listPods(namespace: string, selector: string): Promise<PodState[]> {
  const result = await fetchJson<PodList>(listPath("/api/v1", namespace, "pods", selector));
  return result.items.map((item) => ({
    name: item.metadata?.name ?? "unknown",
    phase: item.status?.phase ?? "Unknown",
    labels: item.metadata?.labels ?? {},
  }));
}

/**
 * The first RayCluster matching the lookup, or undefined when none exists.
 * A failed read rejects, so "no cluster" and "could not ask" stay distinct.
 */
export async function getRayCluster(namespace: string, selector?: string): Promise<RayClusterState | undefined> {
  const result = await fetchJson<RayClusterList>(listPath("/apis/ray.io/v1", namespace, "rayclusters", selector));
  const cluster = result.items[0];
  if (!cluster) return undefined;

  const workerGroup = cluster.spec?.workerGroupSpecs?.[0];
  const conditions = cluster.status?.conditions ?? [];

  return {
    name: cluster.metadata?.name ?? "ray-cluster",
    namespace: cluster.metadata?.namespace ?? namespace,
    state: cluster.status?.state,
    headPodReady: conditions.some((condition) => condition.type === "HeadPodReady" && condition.status === "True"),
    // KubeRay omits these counters entirely when they are zero.
    desiredWorkers: cluster.status?.desiredWorkerReplicas ?? workerGroup?.replicas ?? 0,
    readyWorkers: cluster.status?.readyWorkerReplicas ?? cluster.status?.availableWorkerReplicas ?? 0,
    minWorkers: workerGroup?.minReplicas ?? 0,
    maxWorkers: workerGroup?.maxReplicas ?? 0,
  };
}
