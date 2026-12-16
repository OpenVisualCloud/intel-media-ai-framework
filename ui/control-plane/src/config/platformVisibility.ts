// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { runtimeConfig } from "./runtimeConfig";

/**
 * Hidden, not removed: components the Docker install does not deploy. They are
 * Kubernetes-only, optional toolkit add-ons (Flowise, Langfuse), or Redis, which
 * runs but no Intel Media AI Framework component uses. Their code stays; the
 * Kubernetes profile (not offered in this release, see ENABLED_PLATFORM_PROFILES
 * in runtimeConfig.ts) shows them all. To show one under Docker again, delete
 * its id here. Live and simulated data both filter through this list, so the
 * simulated pages show what a Docker install shows.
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

export const shownOnPlatform = ({ id }: { id: string }) =>
  !(runtimeConfig.app.platformProfile === "docker" && HIDDEN_UNDER_DOCKER.has(id));
