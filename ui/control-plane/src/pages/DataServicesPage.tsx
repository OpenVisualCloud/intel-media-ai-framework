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
import { dataPlatformService } from "../services";
import type { DataServiceSummary } from "../types/dataService";

function DataServiceRow({ service }: { service: DataServiceSummary }) {
  return (
    <li className="rounded-md border border-[var(--color-line)] p-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="text-sm font-medium text-[var(--color-ink)]">{service.name}</p>
          <p className="mt-1 text-sm text-[var(--color-ink-muted)]">{service.purpose}</p>
        </div>
        <StatusBadge status={service.status} size="sm" />
      </div>

      <dl className="mt-3 grid gap-3 text-xs sm:grid-cols-3">
        <div>
          <dt className="uppercase tracking-wide text-[var(--color-ink-muted)]">Scope</dt>
          <dd className="mt-0.5 text-[var(--color-ink)]">
            {service.scope === "imf-shared" ? "Intel Media AI Framework shared service" : "Component-owned"}
          </dd>
        </div>
        <div>
          <dt className="uppercase tracking-wide text-[var(--color-ink-muted)]">Owner</dt>
          <dd className="mt-0.5 text-[var(--color-ink)]">{service.owner ?? "Intel Media AI Framework"}</dd>
        </div>
        <div>
          <dt className="uppercase tracking-wide text-[var(--color-ink-muted)]">Capabilities</dt>
          <dd className="mt-0.5 text-[var(--color-ink)]">{service.capabilities?.join(", ") ?? "—"}</dd>
        </div>
      </dl>

      {service.architecturePending ? (
        <p className="mt-3 rounded-md bg-amber-50 px-3 py-2 text-xs text-amber-900 ring-1 ring-inset ring-amber-200">
          Architecture and integration ownership are not finalised. Storage shown here is not assumed to share one
          server, database or schema.
        </p>
      ) : null}
      {service.note ? <p className="mt-2 text-xs text-[var(--color-ink-muted)]">{service.note}</p> : null}
    </li>
  );
}

export function DataServicesPage() {
  const dataServices = useAsyncData(() => dataPlatformService.getDataServices());
  const adminIntegrations = useAsyncData(() => dataPlatformService.getAdminIntegrations());

  return (
    <>
      <PageHeader
        title="Data Services"
        purpose="Review the data services used by Intel Media AI Framework and its supporting components."
      />

      <AsyncSection state={dataServices} loadingRows={4}>
        {(items) => {
          const shared = items.filter((item) => item.scope === "imf-shared");
          const componentOwned = items.filter((item) => item.scope === "component-owned");

          return (
            <div className="flex flex-col gap-6">
              <SectionCard
                title="Intel Media AI Framework shared data services"
                description="Relational, vector and cache services provided for the Intel Media AI Framework environment. pgvector is a PostgreSQL capability, not a separate database."
              >
                {shared.length === 0 ? (
                  <EmptyState
                    title="No shared data services are reported."
                    description="Shared service summaries will appear here when a data provider returns them."
                  />
                ) : (
                  <ul className="space-y-3">
                    {shared.map((service) => (
                      <DataServiceRow key={service.id} service={service} />
                    ))}
                  </ul>
                )}
              </SectionCard>

              <SectionCard
                title="Component-owned storage"
                description="Storage owned by individual components. No shared database topology is implied."
              >
                {componentOwned.length === 0 ? (
                  <EmptyState
                    title="No component-owned storage is reported."
                    description="Component storage summaries will appear here when a data provider returns them."
                  />
                ) : (
                  <ul className="space-y-3">
                    {componentOwned.map((service) => (
                      <DataServiceRow key={service.id} service={service} />
                    ))}
                  </ul>
                )}
              </SectionCard>
            </div>
          );
        }}
      </AsyncSection>

      <AsyncSection state={adminIntegrations} loadingRows={2}>
        {(items) => {
          const visible = items;
          if (visible.length === 0) {
            return (
              <SectionCard
                title="Database administration"
                description="Deep database administration is handled by a dedicated tool."
              >
                <EmptyState
                  title="No database administration integration is available."
                  description="Set the tool's URL in the runtime configuration to open it from here."
                />
              </SectionCard>
            );
          }
          return (
            <div className="flex flex-col gap-6">
              {visible.map((integration) => (
                <SectionCard
                  key={integration.id}
                  title={integration.name}
                  description={integration.description}
                  actions={
                    <ExternalLinkButton
                      label={`Open ${integration.name}`}
                      urlKey={integration.externalUrlKey}
                      variant="secondary"
                    />
                  }
                >
                  <DefinitionList
                    items={[
                      { label: "Status", value: <StatusBadge status={integration.status} /> },
                      { label: "Note", value: integration.note ?? "—" },
                    ]}
                  />
                </SectionCard>
              ))}
            </div>
          );
        }}
      </AsyncSection>

      <p className="text-xs text-[var(--color-ink-muted)]">
        Keys, values, connection strings and credentials are never displayed in the Control Plane.
      </p>
    </>
  );
}
