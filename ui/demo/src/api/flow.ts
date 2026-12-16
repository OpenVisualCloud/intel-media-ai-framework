// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

/** A flow ID (UUID) or endpoint name; vite.config.ts accepts the same. */
export const FLOW_ID = /^[\w-]{1,100}$/;

const STORAGE_KEY = "imf-demo-flow-id";

/** The flow the user picked; "" means the default, LANGFLOW_FLOW_ID in ui/demo/.env. */
export const getFlowId = () => localStorage.getItem(STORAGE_KEY) ?? "";

export function setFlowId(id: string): void {
  if (id) localStorage.setItem(STORAGE_KEY, id);
  else localStorage.removeItem(STORAGE_KEY);
}

/** Adds the picked flow to a /langflow/... path, for the proxy to route on. */
export function withFlow(path: string): string {
  const id = getFlowId();
  return id ? `${path}${path.includes("?") ? "&" : "?"}flow=${encodeURIComponent(id)}` : path;
}

/**
 * A picked flow lives in localStorage and outlives a reinstall, which gives
 * the default flow a new ID. When Langflow no longer knows it, fall back to
 * the default (LANGFLOW_FLOW_ID) and say so.
 */
export function staleFlowHint(status: number): string {
  if (status !== 404 || !getFlowId()) return "";
  setFlowId("");
  return " The saved Flow override no longer exists and was cleared; send again to use the default flow.";
}
