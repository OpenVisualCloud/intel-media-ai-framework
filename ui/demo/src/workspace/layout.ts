// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { SerializedDockview } from "dockview-react";

/**
 * Serializable workspace layout.
 *
 * `layout` is dockview's own grid description: nested branches with a
 * direction ("row" | "column"), relative sizes, and leaf views holding the
 * panel ids of a tab group plus its active tab. Only layout is persisted,
 * never session or business data.
 */
export type WorkspaceLayout = {
  version: number;
  layout: SerializedDockview;
};

export const LAYOUT_VERSION = 1;
export const LAYOUT_STORAGE_KEY = "imf.workspace.layout";

export function loadLayout(knownPanelIds: string[]): SerializedDockview | null {
  try {
    const raw = localStorage.getItem(LAYOUT_STORAGE_KEY);
    if (!raw) return null;

    const parsed: unknown = JSON.parse(raw);
    if (!isWorkspaceLayout(parsed) || parsed.version !== LAYOUT_VERSION) {
      return null;
    }

    // A layout saved for a different panel set would hide or orphan panels.
    const savedIds = Object.keys(parsed.layout.panels ?? {});
    const samePanels = savedIds.length === knownPanelIds.length && savedIds.every((id) => knownPanelIds.includes(id));

    return samePanels ? parsed.layout : null;
  } catch {
    return null;
  }
}

export function saveLayout(layout: SerializedDockview): void {
  try {
    const payload: WorkspaceLayout = { version: LAYOUT_VERSION, layout };
    localStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify(payload));
  } catch {
    // Storage unavailable or full: the layout simply is not persisted.
  }
}

export function clearLayout(): void {
  try {
    localStorage.removeItem(LAYOUT_STORAGE_KEY);
  } catch {
    // Ignore storage errors.
  }
}

function isWorkspaceLayout(value: unknown): value is WorkspaceLayout {
  if (typeof value !== "object" || value === null) return false;
  const record = value as Record<string, unknown>;
  return typeof record.version === "number" && typeof record.layout === "object" && record.layout !== null;
}
