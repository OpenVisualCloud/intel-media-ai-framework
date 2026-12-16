// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { AgentStep } from "../types/demo";
import { getFlowId, withFlow } from "./flow";

/**
 * Labels for every component output declared by the flow.
 *
 * LangFlow run responses only carry `component_id` and the component's own
 * display name. When a component fans out (a Run Flow node exposing each
 * sub-graph chat output, a router exposing each branch) the useful label lives
 * in the flow definition, so it is fetched once and cached.
 */
export type OutputLabels = {
  /** component_id -> component display name */
  components: Map<string, string>;
  /** `${component_id}::${output_name}` -> output display name */
  outputs: Map<string, string>;
};

const FLOW_ENDPOINT = "/langflow/flow";

let cache: { flowId: string; labels: Promise<OutputLabels> } | null = null;

export function getOutputLabels(): Promise<OutputLabels> {
  const flowId = getFlowId();
  if (cache?.flowId !== flowId) cache = { flowId, labels: fetchOutputLabels().catch(() => emptyLabels()) };
  return cache.labels;
}

async function fetchOutputLabels(): Promise<OutputLabels> {
  const response = await fetch(withFlow(FLOW_ENDPOINT));
  if (!response.ok) return emptyLabels();
  return parseFlowLabels(await response.json());
}

function emptyLabels(): OutputLabels {
  return { components: new Map(), outputs: new Map() };
}

export function parseFlowLabels(payload: unknown): OutputLabels {
  const labels = emptyLabels();
  if (!isRecord(payload)) return labels;
  const data = isRecord(payload.data) ? payload.data : undefined;
  const nodes = Array.isArray(data?.nodes) ? data.nodes : [];

  for (const node of nodes) {
    if (!isRecord(node)) continue;
    const id = typeof node.id === "string" ? node.id : null;
    const nodeData = isRecord(node.data) ? node.data : undefined;
    const inner = isRecord(nodeData?.node) ? nodeData.node : undefined;
    if (!id || !inner) continue;

    const displayName = typeof inner.display_name === "string" ? inner.display_name : "";
    if (displayName) labels.components.set(id, displayName);

    const nodeOutputs = Array.isArray(inner.outputs) ? inner.outputs : [];
    // A single output carries a generic name ("Output Message"); the component
    // name is more descriptive. Fan-out components are the opposite.
    if (nodeOutputs.length < 2) continue;

    for (const output of nodeOutputs) {
      if (!isRecord(output)) continue;
      const name = typeof output.name === "string" ? output.name : null;
      const label = typeof output.display_name === "string" ? output.display_name : "";
      if (name && label) labels.outputs.set(`${id}::${name}`, label);
    }
  }

  return labels;
}

/**
 * Flattens a LangFlow run payload into one labelled step per non-empty
 * component output. Requires `output_type: "debug"`, which is what exposes the
 * intermediate components including sub-graph outputs.
 */
export function collectOutputs(payload: unknown, labels: OutputLabels): AgentStep[] {
  const steps: AgentStep[] = [];
  if (!isRecord(payload)) return steps;
  const groups = Array.isArray(payload.outputs) ? payload.outputs : [];

  for (const group of groups) {
    if (!isRecord(group)) continue;
    const results = Array.isArray(group.outputs) ? group.outputs : [];

    for (const result of results) {
      if (!isRecord(result)) continue;
      const componentId = typeof result.component_id === "string" ? result.component_id : "";
      const componentName =
        labels.components.get(componentId) ||
        (typeof result.component_display_name === "string" ? result.component_display_name : componentId);

      const direct = readText(result.results);
      if (direct) {
        steps.push({
          id: componentId || `step-${steps.length}`,
          agent: componentName,
          text: direct,
          componentId,
        });
        continue;
      }

      // Fan-out components keep one entry per named output.
      const outputs = isRecord(result.outputs) ? result.outputs : undefined;
      if (!outputs) continue;

      for (const [name, value] of Object.entries(outputs)) {
        const text = readText(value);
        if (!text) continue;
        steps.push({
          id: `${componentId}::${name}`,
          agent: labels.outputs.get(`${componentId}::${name}`) || componentName,
          text,
          componentId,
        });
      }
    }
  }

  return steps;
}

/** Pulls the message text out of the several shapes LangFlow uses. */
function readText(value: unknown): string {
  if (typeof value === "string") return value.trim();
  if (!isRecord(value)) return "";

  const message = value.message;
  if (typeof message === "string") return message.trim();
  if (isRecord(message)) {
    if (typeof message.text === "string") return message.text.trim();
    const data = isRecord(message.data) ? message.data : undefined;
    if (typeof data?.text === "string") return data.text.trim();
  }

  const text = value.text;
  if (typeof text === "string") return text.trim();
  if (isRecord(text) && typeof text.text === "string") return text.text.trim();

  return "";
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}
