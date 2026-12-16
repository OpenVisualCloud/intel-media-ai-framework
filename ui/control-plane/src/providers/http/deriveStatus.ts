// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { runtimeConfig } from "../../config/runtimeConfig";
import type { ServiceStatus } from "../../types/status";
import type { ReachabilityResult } from "./httpClient";
import { lookupFor, type ComponentId } from "./clusterCatalog";
import { componentWorkloads, type ClusterSnapshot } from "./clusterSnapshot";

/**
 * Status derivation.
 *
 * The rules live in one module so that the meaning of each status word is
 * defined once. Nothing here invents a value: when a source cannot be read the
 * result is "unknown", never an optimistic "ready".
 */

const SEVERITY: Record<ServiceStatus, number> = {
  ready: 0,
  external: 1,
  unknown: 2,
  "not-configured": 3,
  degraded: 4,
  unavailable: 5,
};

export function worstStatus(...statuses: ServiceStatus[]): ServiceStatus {
  if (statuses.length === 0) return "unknown";
  return statuses.reduce((worst, current) => (SEVERITY[current] > SEVERITY[worst] ? current : worst));
}

/**
 * Derive status from the workloads matched by a component's lookup.
 *
 * The component takes the worst state of its workloads: all replicas ready is
 * `ready`, a partial rollout is `degraded`, and zero ready replicas while
 * some are desired is `unavailable`. When the lookup matched nothing the
 * component is not deployed, which is `not-configured` rather than a failure.
 */
export function statusFromWorkloads(snapshot: ClusterSnapshot, id: ComponentId): ServiceStatus {
  const found = componentWorkloads(snapshot, id);
  if (!found) return "unknown";
  if (found.length === 0) return "not-configured";

  return worstStatus(
    ...found.map((workload): ServiceStatus => {
      if (workload.desired === 0) return "not-configured";
      if (workload.ready === 0) return "unavailable";
      if (workload.ready < workload.desired) return "degraded";
      return "ready";
    }),
  );
}

/**
 * Shown for components that only workload state can describe. The Docker
 * profile has no cluster API, so their state is honestly unknown.
 */
export const NOT_OBSERVABLE_IN_DOCKER =
  "Not checked under the Docker profile: there is no cluster API, and this component exposes no HTTP health endpoint to the control plane.";

/** Replica counts across a component's workloads, for a human-readable summary. */
export function describeWorkloads(snapshot: ClusterSnapshot, id: ComponentId): string {
  if (runtimeConfig.app.platformProfile === "docker") {
    return NOT_OBSERVABLE_IN_DOCKER;
  }
  const found = componentWorkloads(snapshot, id);
  if (!found) return "Cluster state unavailable";
  if (found.length === 0) {
    const { namespace, selector } = lookupFor(id);
    const scope = namespace === "*" ? "any namespace" : `namespace ${namespace}`;
    return `No workload matches ${selector} in ${scope}`;
  }

  const ready = found.reduce((total, workload) => total + workload.ready, 0);
  const desired = found.reduce((total, workload) => total + workload.desired, 0);
  return `${ready}/${desired} replicas ready`;
}

/**
 * Interpret an HTTP reachability probe.
 *
 * Any answer proves something is listening. 5xx means the route resolves but
 * the application behind it is failing. 404 means something answered but not
 * the expected service. 401, 403 and redirects (typically to a login page) are
 * healthy answers from a protected service, so they count as serving.
 *
 * Probes use `redirect: "manual"`, so a redirect arrives as an opaque response
 * with status 0.
 */
export function statusFromReachability(result: ReachabilityResult | undefined): ServiceStatus {
  if (!result) return "unknown";
  if (result.notConfigured) return "not-configured";
  if (!result.reachable) return "unavailable";

  const status = result.status ?? 0;
  if (status >= 500) return "unavailable";
  if (status === 404) return "degraded";
  return "ready";
}

export function describeReachability(result: ReachabilityResult | undefined): string {
  if (!result) return "No probe result available";
  if (result.notConfigured) return "No URL configured";
  if (!result.reachable) return result.error ?? "Destination unreachable";

  const status = result.status ?? 0;
  if (status === 0) return "Serving, redirects";
  if (status >= 500) return `Responding with HTTP ${status}`;
  if (status === 404) return `Reachable, health path returned HTTP ${status}`;
  if (status === 401 || status === 403) {
    return `Serving, authentication required (HTTP ${status})`;
  }
  return `Serving (HTTP ${status})`;
}

/**
 * Combine cluster state with a reachability probe.
 *
 * The workload answers "is it running", the probe answers "can it be used".
 * Reporting the more severe of the two avoids showing Ready for a pod that is
 * running but not serving through its ingress.
 *
 * A probe that was not made (no URL configured) says nothing about a workload
 * the cluster reports, so it only decides the result when no cluster state is
 * available, as under the Docker profile. Under Kubernetes, an unreadable
 * cluster with no probe stays unknown: the component may well be deployed.
 */
export function combinedStatus(workloadStatus: ServiceStatus, probeStatus: ServiceStatus): ServiceStatus {
  if (workloadStatus === "unknown") {
    const clusterExpected = runtimeConfig.app.platformProfile === "kubernetes";
    return clusterExpected && probeStatus === "not-configured" ? "unknown" : probeStatus;
  }
  if (probeStatus === "unknown" || probeStatus === "not-configured") {
    return workloadStatus;
  }
  return worstStatus(workloadStatus, probeStatus);
}
