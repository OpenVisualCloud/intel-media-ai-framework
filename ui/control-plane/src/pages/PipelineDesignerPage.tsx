// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { AsyncSection } from "../components/AsyncSection";
import { DefinitionList } from "../components/DefinitionList";
import { ExternalLinkButton } from "../components/ExternalLinkButton";
import { PageHeader } from "../components/PageHeader";
import { SectionCard } from "../components/SectionCard";
import { StatusBadge } from "../components/StatusBadge";
import { EmptyState } from "../components/EmptyState";
import { useAsyncData } from "../hooks/useAsyncData";
import { pipelineService } from "../services";
import type { DesignerIntegration } from "../types/pipeline";

function DesignerSection({ designer }: { designer: DesignerIntegration }) {
  const isPrimary = designer.role === "primary";
  return (
    <SectionCard
      title={designer.name}
      description={designer.description}
      actions={
        <ExternalLinkButton
          label={`Open ${designer.name}`}
          urlKey={designer.externalUrlKey}
          variant={isPrimary ? "primary" : "secondary"}
        />
      }
    >
      <DefinitionList
        columns={3}
        items={[
          {
            label: "Role",
            value: isPrimary ? "Primary Intel Media AI Framework designer" : "External designer",
          },
          {
            label: "Management",
            value: designer.ownership === "external" ? "External / unmanaged" : "Intel Media AI Framework managed",
          },
          { label: "Status", value: <StatusBadge status={designer.status} /> },
        ]}
      />
      {designer.note ? <p className="mt-4 text-sm text-[var(--color-ink-muted)]">{designer.note}</p> : null}
    </SectionCard>
  );
}

export function PipelineDesignerPage() {
  const designers = useAsyncData(() => pipelineService.getDesigners());
  const registry = useAsyncData(() => pipelineService.getRegistryPlaceholder());

  return (
    <>
      <PageHeader
        title="Pipeline Designer"
        purpose="Open the supported pipeline-design workspaces used with this Intel Media AI Framework environment."
      />

      <AsyncSection state={designers} loadingRows={4}>
        {(items) => {
          const visible = items;
          if (visible.length === 0) {
            return (
              <EmptyState
                title="No pipeline designer is available."
                description="No pipeline designer is known to this environment."
              />
            );
          }
          return (
            <div className="flex flex-col gap-6">
              {visible.map((designer) => (
                <DesignerSection key={designer.id} designer={designer} />
              ))}
            </div>
          );
        }}
      </AsyncSection>

      <AsyncSection state={registry} loadingRows={2}>
        {(placeholder) => (
          <SectionCard title={placeholder.title} description={placeholder.description}>
            <ul className="grid gap-2 text-sm text-[var(--color-ink-muted)] sm:grid-cols-2 lg:grid-cols-3">
              {placeholder.plannedFields.map((field) => (
                <li key={field} className="rounded-md bg-slate-50 px-3 py-2 ring-1 ring-inset ring-[var(--color-line)]">
                  {field}
                </li>
              ))}
            </ul>
            <p className="mt-4 text-xs text-[var(--color-ink-muted)]">
              Planned capability. Graph editing and node configuration remain owned by the designer workspace.
            </p>
          </SectionCard>
        )}
      </AsyncSection>
    </>
  );
}
