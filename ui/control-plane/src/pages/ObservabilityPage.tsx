// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { runtimeConfig } from "../config/runtimeConfig";
import { AsyncSection } from "../components/AsyncSection";
import { ComingSoon } from "../components/ComingSoon";
import { DefinitionList } from "../components/DefinitionList";
import { EmptyState } from "../components/EmptyState";
import { ExternalLinkButton } from "../components/ExternalLinkButton";
import { PageHeader } from "../components/PageHeader";
import { SectionCard } from "../components/SectionCard";
import { StatusBadge } from "../components/StatusBadge";
import { useAsyncData } from "../hooks/useAsyncData";
import { observabilityService } from "../services";

export function ObservabilityPage() {
  if (runtimeConfig.app.platformProfile !== "docker") return <ObservabilityView />;
  return (
    <>
      <PageHeader
        title="Observability"
        purpose="Open the correct operational-analysis tool for the question you are investigating."
      />
      <ComingSoon
        title="Not part of the Docker Compose installation"
        description="The observability stack is not part of the Docker Compose installation. When it is deployed, this page shows:"
        plannedCapabilities={[
          "Grafana: infrastructure metrics and logs",
          "Langfuse: LLM traces",
          "Prometheus and Alertmanager",
          "Loki",
          "OpenTelemetry Collector",
          "MinIO",
        ]}
      />
    </>
  );
}

function ObservabilityView() {
  const integrations = useAsyncData(() => observabilityService.getObservabilityIntegrations());
  const advanced = useAsyncData(() => observabilityService.getAdvancedComponents());

  return (
    <>
      <PageHeader
        title="Observability"
        purpose="Open the correct operational-analysis tool for the question you are investigating."
      />

      <AsyncSection state={integrations} loadingRows={3}>
        {(items) =>
          items.length === 0 ? (
            <EmptyState
              title="No observability integrations are enabled."
              description="Enable and configure Grafana or Langfuse to open them from here."
            />
          ) : (
            <div className="flex flex-col gap-6">
              {items.map((integration) => (
                <SectionCard
                  key={integration.id}
                  title={integration.name}
                  description={integration.description}
                  actions={
                    <ExternalLinkButton label={`Open ${integration.name}`} urlKey={integration.externalUrlKey} />
                  }
                >
                  <DefinitionList
                    items={[
                      { label: "Purpose", value: integration.purpose },
                      { label: "Status", value: <StatusBadge status={integration.status} /> },
                    ]}
                  />
                </SectionCard>
              ))}
            </div>
          )
        }
      </AsyncSection>

      <SectionCard
        title="Advanced monitoring components"
        description="Supporting components behind the primary observability tools."
        bodyPadding={false}
      >
        <div className="px-5 py-4">
          <AsyncSection state={advanced} loadingRows={4}>
            {(items) =>
              items.length === 0 ? (
                <EmptyState
                  title="No supporting components are reported."
                  description="Supporting monitoring components will appear here when they are represented."
                />
              ) : (
                <ul className="divide-y divide-[var(--color-line)]">
                  {items.map((component) => (
                    <li
                      key={component.id}
                      className="flex flex-wrap items-center justify-between gap-3 py-3 first:pt-0 last:pb-0"
                    >
                      <div>
                        <p className="text-sm font-medium text-[var(--color-ink)]">{component.name}</p>
                        <p className="text-sm text-[var(--color-ink-muted)]">
                          {component.role}
                          {component.note ? ` — ${component.note}` : ""}
                        </p>
                      </div>
                      <StatusBadge status={component.status} size="sm" />
                    </li>
                  ))}
                </ul>
              )
            }
          </AsyncSection>
        </div>
      </SectionCard>

      <p className="text-xs text-[var(--color-ink-muted)]">
        The Control Plane gives a concise platform summary. Charts, trace queries and log queries remain in Grafana and
        Langfuse.
      </p>
    </>
  );
}
