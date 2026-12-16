// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { AsyncSection } from "../components/AsyncSection";
import { DefinitionList } from "../components/DefinitionList";
import { EmptyState } from "../components/EmptyState";
import { ExternalLinkButton } from "../components/ExternalLinkButton";
import { PageHeader } from "../components/PageHeader";
import { SectionCard } from "../components/SectionCard";
import { StatusBadge } from "../components/StatusBadge";
import { useAsyncData } from "../hooks/useAsyncData";
import { modelService } from "../services";
import type { ModelSummary } from "../types/model";

/** Totals are derived from the current response, never hardcoded. */
function summariseBackends(models: ModelSummary[]) {
  return {
    operational: models.filter((model) => model.status === "ready").length,
    unavailable: models.filter((model) => model.status === "unavailable").length,
    total: models.length,
  };
}

export function ModelsMcpPage() {
  const gateway = useAsyncData(() => modelService.getGateway());
  const models = useAsyncData(() => modelService.getModels());
  const mcp = useAsyncData(() => modelService.getMcpSummary());

  return (
    <>
      <PageHeader
        title="Models & MCP"
        purpose="View the model and MCP capabilities available to this Intel Media AI Framework environment."
      />

      <SectionCard
        title="LiteLLM"
        description="Model and MCP administration surface. Full configuration remains in LiteLLM."
        actions={<ExternalLinkButton label="Open LiteLLM" urlKey="litellmUrl" />}
      >
        <DefinitionList
          items={[
            { label: "Purpose", value: "Gateway for model routing and MCP management" },
            {
              label: "Status",
              value: gateway.data ? (
                <StatusBadge status={gateway.data.status} />
              ) : gateway.loading ? (
                "Checking…"
              ) : (
                <StatusBadge status="unknown" />
              ),
              hint: gateway.data?.summary,
            },
          ]}
        />
      </SectionCard>

      <SectionCard
        title="Model catalog"
        description="Read-only Intel Media AI Framework summary of models known to this environment."
        bodyPadding={false}
      >
        <div className="px-5 py-4">
          <AsyncSection state={models} loadingRows={4}>
            {(items) =>
              items.length === 0 ? (
                <EmptyState
                  title="No models are available."
                  description="Model summaries will appear here once a model provider returns catalog data."
                />
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[38rem] border-collapse text-sm">
                    <thead>
                      <tr className="border-b border-[var(--color-line)] text-left text-xs uppercase tracking-wide text-[var(--color-ink-muted)]">
                        <th scope="col" className="py-2 pr-4 font-medium">
                          Model
                        </th>
                        <th scope="col" className="px-4 py-2 font-medium">
                          Capability
                        </th>
                        <th scope="col" className="px-4 py-2 font-medium">
                          Serving backend
                        </th>
                        <th scope="col" className="px-4 py-2 font-medium">
                          Status
                        </th>
                        <th scope="col" className="px-4 py-2 font-medium">
                          Note
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {items.map((model) => (
                        <tr key={model.id} className="border-b border-[var(--color-line)] align-top last:border-b-0">
                          <th scope="row" className="py-3 pr-4 text-left font-medium text-[var(--color-ink)]">
                            {model.name}
                          </th>
                          <td className="px-4 py-3 text-[var(--color-ink-muted)]">{model.capability}</td>
                          <td className="px-4 py-3 text-[var(--color-ink-muted)]">{model.backend}</td>
                          <td className="px-4 py-3">
                            <StatusBadge status={model.status} size="sm" />
                          </td>
                          <td className="px-4 py-3 text-[var(--color-ink-muted)]">{model.note ?? "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )
            }
          </AsyncSection>
        </div>
      </SectionCard>

      <SectionCard title="Model-serving status" description="Counts are calculated from the current catalog response.">
        <AsyncSection state={models} loadingRows={2}>
          {(items) => {
            const totals = summariseBackends(items);
            return (
              <DefinitionList
                columns={3}
                items={[
                  { label: "Operational backends", value: String(totals.operational) },
                  { label: "Unavailable backends", value: String(totals.unavailable) },
                  { label: "Models listed", value: String(totals.total) },
                ]}
              />
            );
          }}
        </AsyncSection>
      </SectionCard>

      <SectionCard
        title="MCP availability"
        description="An MCP server hosts and exposes tools. An MCP tool is an individual callable capability exposed by a server."
      >
        <AsyncSection state={mcp} loadingRows={2}>
          {(summary) =>
            summary.servers.length === 0 ? (
              <EmptyState title="No MCP server is currently configured." description={summary.note} />
            ) : (
              <ul className="space-y-2">
                {summary.servers.map((server) => (
                  <li
                    key={server.id}
                    className="flex items-center justify-between rounded-md border border-[var(--color-line)] px-4 py-3 text-sm"
                  >
                    <span className="font-medium">{server.name}</span>
                    <span className="text-[var(--color-ink-muted)]">
                      {server.toolCount === undefined ? server.summary : `${server.toolCount} tools`}
                    </span>
                    <StatusBadge status={server.status} size="sm" />
                  </li>
                ))}
              </ul>
            )
          }
        </AsyncSection>
      </SectionCard>
    </>
  );
}
