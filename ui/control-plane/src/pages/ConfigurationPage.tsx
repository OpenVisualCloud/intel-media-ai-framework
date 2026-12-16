// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { AsyncSection } from "../components/AsyncSection";
import { DefinitionList } from "../components/DefinitionList";
import { PageHeader } from "../components/PageHeader";
import { SectionCard } from "../components/SectionCard";
import { getIntegrationUrl } from "../config/runtimeConfig";
import { useAsyncData } from "../hooks/useAsyncData";
import { configurationService } from "../services";
import type { ComponentEnablementState } from "../types/configuration";

const ENABLEMENT_LABELS: Record<ComponentEnablementState, string> = {
  enabled: "Enabled",
  disabled: "Disabled",
  external: "External",
  unavailable: "Unavailable",
  "not-configured": "Not configured",
  unknown: "Unknown",
};

const ENABLEMENT_STYLES: Record<ComponentEnablementState, string> = {
  enabled: "bg-emerald-50 text-emerald-800 ring-emerald-200",
  disabled: "bg-slate-100 text-slate-700 ring-slate-300",
  external: "bg-sky-50 text-sky-800 ring-sky-200",
  unavailable: "bg-red-50 text-red-800 ring-red-200",
  "not-configured": "bg-slate-100 text-slate-700 ring-slate-300",
  unknown: "bg-slate-50 text-slate-600 ring-slate-200",
};

function EnablementTag({ state }: { state: ComponentEnablementState }) {
  return (
    <span
      className={`inline-flex rounded-full px-2 py-0.5 text-[11px] font-medium ring-1 ring-inset ${ENABLEMENT_STYLES[state]}`}
    >
      {ENABLEMENT_LABELS[state]}
    </span>
  );
}

export function ConfigurationPage() {
  const preview = useAsyncData(() => configurationService.getConfigurationPreview());

  return (
    <>
      <PageHeader
        title="Configuration"
        purpose="Preview the configuration that drives Intel Media AI Framework integrations. Changes are not applied in UI V0."
        status={
          <span className="rounded-full bg-slate-100 px-2.5 py-1 text-xs font-medium text-[var(--color-ink)] ring-1 ring-inset ring-[var(--color-line)]">
            Read-only preview
          </span>
        }
      />

      <AsyncSection state={preview} loadingRows={5}>
        {(config) => (
          <div className="flex flex-col gap-6">
            <SectionCard
              title="Deployment profile"
              description="Display-only representation of the current deployment."
            >
              <DefinitionList
                columns={3}
                items={[
                  { label: "Environment", value: config.profile.environmentName },
                  { label: "Deployment mode", value: config.profile.deploymentMode },
                  {
                    label: "Configuration source",
                    value: config.profile.configurationSource,
                  },
                  ...(config.profile.lastAppliedState
                    ? [
                        {
                          label: "Last applied state",
                          value: config.profile.lastAppliedState,
                        },
                      ]
                    : []),
                ]}
              />
            </SectionCard>

            <SectionCard
              title="Component enablement"
              description="Informational states only. These are not working toggles."
            >
              <ul className="grid gap-2 sm:grid-cols-2">
                {config.components.map((component) => (
                  <li
                    key={component.id}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--color-line)] px-4 py-2.5"
                  >
                    <div>
                      <p className="text-sm text-[var(--color-ink)]">{component.name}</p>
                      {component.note ? (
                        <p className="text-xs text-[var(--color-ink-muted)]">{component.note}</p>
                      ) : null}
                    </div>
                    <EnablementTag state={component.state} />
                  </li>
                ))}
              </ul>
            </SectionCard>

            <SectionCard
              title="Integration endpoints"
              description="Endpoint values are resolved through the centralised runtime configuration."
              bodyPadding={false}
            >
              <div className="overflow-x-auto px-5 py-4">
                <table className="w-full min-w-[34rem] border-collapse text-sm">
                  <thead>
                    <tr className="border-b border-[var(--color-line)] text-left text-xs uppercase tracking-wide text-[var(--color-ink-muted)]">
                      <th scope="col" className="py-2 pr-4 font-medium">
                        Integration
                      </th>
                      <th scope="col" className="px-4 py-2 font-medium">
                        Endpoint
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {config.endpoints.map((endpoint) => {
                      const url = getIntegrationUrl(endpoint.urlKey);
                      return (
                        <tr key={endpoint.id} className="border-b border-[var(--color-line)] last:border-b-0">
                          <th scope="row" className="py-3 pr-4 text-left font-medium text-[var(--color-ink)]">
                            {endpoint.name}
                          </th>
                          <td className="px-4 py-3 break-all text-[var(--color-ink-muted)]">
                            {url ?? "Not configured"}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </SectionCard>

            <SectionCard
              title="Credential references"
              description="References only. Passwords, tokens, keys and secret contents are never displayed."
              bodyPadding={false}
            >
              <div className="overflow-x-auto px-5 py-4">
                <table className="w-full min-w-[34rem] border-collapse text-sm">
                  <thead>
                    <tr className="border-b border-[var(--color-line)] text-left text-xs uppercase tracking-wide text-[var(--color-ink-muted)]">
                      <th scope="col" className="py-2 pr-4 font-medium">
                        Service
                      </th>
                      <th scope="col" className="px-4 py-2 font-medium">
                        Configured
                      </th>
                      <th scope="col" className="px-4 py-2 font-medium">
                        Source
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {config.credentials.map((credential) => (
                      <tr key={credential.id} className="border-b border-[var(--color-line)] last:border-b-0">
                        <th scope="row" className="py-3 pr-4 text-left font-medium text-[var(--color-ink)]">
                          {credential.service}
                          {credential.referenceName ? (
                            <span className="mt-0.5 block font-mono text-xs font-normal text-[var(--color-ink-muted)]">
                              {credential.referenceName}
                            </span>
                          ) : null}
                        </th>
                        <td className="px-4 py-3 text-[var(--color-ink-muted)]">
                          {credential.configured ? "Yes" : "No"}
                        </td>
                        <td className="px-4 py-3 text-[var(--color-ink-muted)]">{credential.sourceType}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </SectionCard>

            <SectionCard
              title="Source configuration files"
              description="File names are listed for orientation. The Control Plane does not read or modify repository files."
            >
              <ul className="space-y-2">
                {config.sourceFiles.map((file) => (
                  <li key={file.id} className="rounded-md border border-[var(--color-line)] px-4 py-3">
                    <p className="font-mono text-sm text-[var(--color-ink)]">{file.fileName}</p>
                    <p className="mt-1 text-sm text-[var(--color-ink-muted)]">{file.purpose}</p>
                  </li>
                ))}
              </ul>
            </SectionCard>

            <SectionCard title="Installation and updates" description="Planned capability.">
              <p className="text-sm text-[var(--color-ink-muted)]">{config.installationNote}</p>
            </SectionCard>
          </div>
        )}
      </AsyncSection>
    </>
  );
}
