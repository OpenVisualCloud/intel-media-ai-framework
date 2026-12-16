// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

export type ServiceStatus = "ready" | "degraded" | "unavailable" | "not-configured" | "unknown" | "external";

export const SERVICE_STATUS_VALUES: ServiceStatus[] = [
  "ready",
  "degraded",
  "unavailable",
  "not-configured",
  "unknown",
  "external",
];

/** Any unrecognised value degrades safely to "unknown". */
export function normalizeStatus(value: unknown): ServiceStatus {
  return SERVICE_STATUS_VALUES.includes(value as ServiceStatus) ? (value as ServiceStatus) : "unknown";
}

export const STATUS_LABELS: Record<ServiceStatus, string> = {
  ready: "Ready",
  degraded: "Degraded",
  unavailable: "Unavailable",
  "not-configured": "Not configured",
  unknown: "Unknown",
  external: "External",
};

/** Statuses that represent something an administrator may need to act on. */
export const ATTENTION_STATUSES: ServiceStatus[] = ["degraded", "unavailable", "not-configured"];

export function needsAttention(status: ServiceStatus): boolean {
  return ATTENTION_STATUSES.includes(status);
}
