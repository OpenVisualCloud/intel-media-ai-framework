// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { RayService } from "../../services/serviceContracts";
import type { RayClusterSummary } from "../../types/ray";
import { runtimeConfig } from "../../config/runtimeConfig";
import { RAY_NODE_TYPE_LABEL } from "./clusterCatalog";
import { getClusterSnapshot } from "./clusterSnapshot";
import { readRay, readWorkloadComponent } from "./componentStatus";

/**
 * Live Ray cluster summary.
 *
 * Under Kubernetes, head and worker state come from the RayCluster resource and
 * the pods KubeRay labels. Under Docker only the dashboard can be probed, so
 * head and worker state are unknown. Job listings are not read in either case,
 * so jobs are reported as unknown rather than guessed.
 */
export function createHttpRayProvider(): RayService {
  return {
    async getClusterSummary(): Promise<RayClusterSummary> {
      const snapshot = await getClusterSnapshot();
      const { found, cluster, pods } = snapshot.ray;
      const ray = readRay(snapshot);

      const operator = {
        name: "KubeRay Operator",
        description: "Kubernetes controller used to manage Ray resources.",
        status: readWorkloadComponent(snapshot, "kubeRayOperator").status,
      };

      if (!cluster) {
        return {
          clusterStatus: ray.status,
          head: { status: "unknown", state: "Unknown" },
          workers: { status: "unknown", state: "Unknown" },
          jobs: { status: "unknown", state: "Unknown" },
          note:
            runtimeConfig.app.platformProfile === "docker"
              ? `Head and worker state need the Kubernetes profile. ${ray.summary}.`
              : found === false
                ? "No RayCluster resource exists in the configured namespace, so Ray is not deployed."
                : "No RayCluster resource could be read, so cluster state is unknown.",
          operator,
        };
      }

      // Pod counts are shown only when the pods could be listed; readiness
      // itself comes from the RayCluster status.
      const runningWithRole = (role: string) =>
        pods?.filter((pod) => pod.labels[RAY_NODE_TYPE_LABEL] === role && pod.phase === "Running").length;

      const headCount = runningWithRole("head");
      const workerCount = cluster.readyWorkers;
      const headStatus = cluster.headPodReady ? "ready" : "unavailable";

      const workerNote =
        cluster.maxWorkers === 0
          ? "The worker group is configured with a maximum of zero replicas, so no workers can start."
          : "No worker pods are running, so tasks cannot be distributed beyond the head node.";

      return {
        clusterStatus: ray.status,
        head: {
          status: headStatus,
          state: cluster.headPodReady ? "Available" : "Not ready",
          count: headCount,
        },
        workers: {
          status: workerCount > 0 ? "ready" : "unavailable",
          state: workerCount > 0 ? "Available" : "None",
          count: runningWithRole("worker"),
        },
        jobs: {
          status: "unknown",
          state: "Not available",
        },
        note:
          workerCount > 0
            ? `The cluster reports state "${cluster.state ?? "unknown"}" with ${workerCount} worker(s) running.`
            : workerNote,
        operator,
      };
    },
  };
}
