import { runtimeConfig } from "../config/runtimeConfig";
import { AsyncSection } from "../components/AsyncSection";
import { ComingSoon } from "../components/ComingSoon";
import { DefinitionList } from "../components/DefinitionList";
import { ExternalLinkButton } from "../components/ExternalLinkButton";
import { PageHeader } from "../components/PageHeader";
import { SectionCard } from "../components/SectionCard";
import { StatusBadge } from "../components/StatusBadge";
import { useAsyncData } from "../hooks/useAsyncData";
import { rayService } from "../services";

export function DistributedExecutionPage() {
  if (runtimeConfig.app.platformProfile !== "docker") return <RayClusterView />;
  return (
    <>
      <PageHeader
        title="Distributed Execution"
        purpose="Review the Ray cluster summary and open the Ray Dashboard for detailed inspection."
      />
      <ComingSoon
        title="This page will be available for Kubernetes deployments"
        description="Ray is not part of the Docker installation. With a Kubernetes deployment, this page shows:"
        plannedCapabilities={[
          "Ray cluster status",
          "Head node and workers",
          "Jobs",
          "KubeRay operator",
          "Link to the Ray Dashboard",
        ]}
      />
    </>
  );
}

function RayClusterView() {
  const cluster = useAsyncData(() => rayService.getClusterSummary());

  return (
    <>
      <PageHeader
        title="Distributed Execution"
        purpose="Review the Ray cluster summary and open the Ray Dashboard for detailed inspection."
      />

      <AsyncSection state={cluster} loadingRows={4}>
        {(summary) => (
          <div className="flex flex-col gap-6">
            <SectionCard
              title="Ray cluster"
              description="Component-level summary of the distributed-execution cluster."
              actions={<ExternalLinkButton label="Open Ray Dashboard" urlKey="rayDashboardUrl" />}
            >
              <DefinitionList
                columns={2}
                items={[
                  {
                    label: "Cluster status",
                    value: <StatusBadge status={summary.clusterStatus} />,
                  },
                  {
                    label: "Head node",
                    value: (
                      <span className="flex items-center gap-2">
                        {summary.head.state}
                        <StatusBadge status={summary.head.status} size="sm" />
                      </span>
                    ),
                  },
                  {
                    label: "Workers",
                    value: (
                      <span className="flex items-center gap-2">
                        {summary.workers.state}
                        <StatusBadge status={summary.workers.status} size="sm" />
                      </span>
                    ),
                  },
                  {
                    label: "Jobs",
                    value: (
                      <span className="flex items-center gap-2">
                        {summary.jobs.state}
                        <StatusBadge status={summary.jobs.status} size="sm" />
                      </span>
                    ),
                  },
                ]}
              />
              <p className="mt-4 text-sm text-[var(--color-ink-muted)]">{summary.note}</p>
            </SectionCard>

            <SectionCard
              title="Supporting infrastructure"
              description="Technical detail behind Ray resource management. Not a separate administration destination."
            >
              <div className="flex flex-wrap items-start justify-between gap-3 rounded-md border border-[var(--color-line)] p-4">
                <div>
                  <p className="text-sm font-medium text-[var(--color-ink)]">{summary.operator.name}</p>
                  <p className="mt-1 text-sm text-[var(--color-ink-muted)]">{summary.operator.description}</p>
                </div>
                <StatusBadge status={summary.operator.status} size="sm" />
              </div>
            </SectionCard>
          </div>
        )}
      </AsyncSection>

      <p className="text-xs text-[var(--color-ink-muted)]">
        Job submission and cluster scaling are not available in the Control Plane V0.
      </p>
    </>
  );
}
