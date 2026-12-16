// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { AsyncSection } from "../components/AsyncSection";
import { DefinitionList } from "../components/DefinitionList";
import { EmptyState } from "../components/EmptyState";
import { IntegrationCard } from "../components/IntegrationCard";
import { PageHeader } from "../components/PageHeader";
import { SectionCard } from "../components/SectionCard";
import { ServiceReadinessList } from "../components/ServiceReadinessList";
import { StatusBadge } from "../components/StatusBadge";
import { getDataSourceLabel, getIntegrationUrl, getPlatformProfileLabel, runtimeConfig } from "../config/runtimeConfig";
import { useAsyncData } from "../hooks/useAsyncData";
import { platformService } from "../services";
import type { IntegrationCardModel } from "../types/integration";
import { needsAttention } from "../types/status";

/**
 * Every integration stays visible. One without a URL reports "Not configured"
 * with a disabled action, so no card is hidden by configuration.
 */
function isIntegrationVisible(integration: IntegrationCardModel): boolean {
  return integration.enabled;
}

export function OverviewPage() {
  const integrations = useAsyncData(() => platformService.getIntegrations());
  const readiness = useAsyncData(() => platformService.getServiceReadiness());

  return (
    <>
      <PageHeader
        title="Overview"
        purpose="Manage and inspect the services that support the Intel Media AI Framework environment."
      />

      <SectionCard
        title="Platform summary"
        description="Use the integration cards to open existing administration systems and the readiness list to review the current platform state. V0 is an administration portal, not a complete operational-control system."
      >
        <DefinitionList
          columns={2}
          items={[
            { label: "Environment", value: runtimeConfig.app.environmentName },
            { label: "Platform", value: getPlatformProfileLabel() },
            {
              label: "Data source",
              value: getDataSourceLabel(),
              hint:
                runtimeConfig.app.dataSourceMode === "live"
                  ? "Status is read from the platform when the page loads."
                  : "Page content is served by built-in simulated data, not the platform.",
            },
          ]}
        />
      </SectionCard>

      <SectionCard
        title="Core integrations"
        description="Major administration destinations and Intel Media AI Framework platform areas."
        bodyPadding
      >
        <AsyncSection state={integrations} loadingRows={4}>
          {(items) => {
            const visible = items.filter(isIntegrationVisible);
            if (visible.length === 0) {
              return (
                <EmptyState
                  title="No integrations are enabled."
                  description="Enable integrations through the runtime configuration to see administration destinations here."
                />
              );
            }
            return (
              <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
                {visible.map((integration) => (
                  <IntegrationCard key={integration.id} integration={integration} />
                ))}
              </div>
            );
          }}
        </AsyncSection>
      </SectionCard>

      <SectionCard
        title="Service readiness"
        description="Component-level state across the Intel Media AI Framework environment."
        bodyPadding={false}
      >
        <div className="px-5 py-4">
          <AsyncSection state={readiness} loadingRows={5}>
            {(items) =>
              items.length === 0 ? (
                <EmptyState
                  title="No readiness information is available."
                  description="Component readiness will appear here once a readiness provider is available."
                />
              ) : (
                <ServiceReadinessList items={items} />
              )
            }
          </AsyncSection>
        </div>
      </SectionCard>

      <SectionCard
        title="Current issues and unavailable components"
        description="Components that are degraded, unavailable, or not yet configured."
      >
        <AsyncSection state={readiness} loadingRows={3}>
          {(items) => {
            const issues = items.filter((item) => needsAttention(item.status));
            if (issues.length === 0) {
              return (
                <EmptyState
                  title="No component issues are reported."
                  description="Degraded, unavailable and not-configured components will be listed here."
                />
              );
            }
            return (
              <ul className="grid gap-3 sm:grid-cols-2">
                {issues.map((issue) => (
                  <li key={issue.id} className="rounded-md border border-[var(--color-line)] p-4">
                    <div className="flex items-start justify-between gap-3">
                      <p className="text-sm font-medium text-[var(--color-ink)]">{issue.name}</p>
                      <StatusBadge status={issue.status} size="sm" />
                    </div>
                    <p className="mt-2 text-sm text-[var(--color-ink-muted)]">{issue.details ?? issue.summary}</p>
                  </li>
                ))}
              </ul>
            );
          }}
        </AsyncSection>
      </SectionCard>

      {getIntegrationUrl("litellmUrl") ? null : (
        <p className="text-xs text-[var(--color-ink-muted)]">
          Some external destinations are not configured. Actions for missing URLs are disabled instead of opening a
          broken link.
        </p>
      )}
    </>
  );
}
