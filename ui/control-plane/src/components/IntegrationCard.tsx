// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { Link } from "react-router-dom";
import type { IntegrationCardModel } from "../types/integration";
import { ExternalLinkButton } from "./ExternalLinkButton";
import { StatusBadge } from "./StatusBadge";

interface IntegrationCardProps {
  integration: IntegrationCardModel;
}

/** Navigation and orientation card. Not a health diagnostics surface. */
export function IntegrationCard({ integration }: IntegrationCardProps) {
  const { primaryAction, secondaryAction } = integration;

  return (
    <article className="flex h-full flex-col justify-between rounded-lg border border-[var(--color-line)] bg-[var(--color-surface)] p-5 shadow-sm">
      <div>
        <div className="flex items-start justify-between gap-3">
          <h3 className="text-base font-semibold text-[var(--color-ink)]">{integration.name}</h3>
          <StatusBadge status={integration.status} size="sm" />
        </div>
        <p className="mt-1 text-sm text-[var(--color-ink-muted)]">{integration.description}</p>
        {integration.summary ? <p className="mt-3 text-sm text-[var(--color-ink)]">{integration.summary}</p> : null}
      </div>

      <div className="mt-5 flex flex-wrap items-center gap-2">
        {primaryAction?.type === "open-external" ? (
          <ExternalLinkButton label={primaryAction.label} urlKey={integration.externalUrlKey} />
        ) : null}

        {primaryAction?.type === "navigate-internal" && primaryAction.target ? (
          <Link
            to={primaryAction.target}
            className="inline-flex items-center rounded-md bg-[var(--color-brand)] px-3 py-1.5 text-sm font-medium text-white hover:bg-[var(--color-brand-strong)]"
          >
            {primaryAction.label}
          </Link>
        ) : null}

        {primaryAction?.type === "disabled" ? (
          <button
            type="button"
            disabled
            aria-disabled="true"
            className="cursor-not-allowed rounded-md bg-slate-100 px-3 py-1.5 text-sm font-medium text-slate-400 ring-1 ring-inset ring-slate-200"
          >
            {primaryAction.label}
          </button>
        ) : null}

        {secondaryAction?.type === "navigate-internal" && secondaryAction.target ? (
          <Link
            to={secondaryAction.target}
            className="inline-flex items-center rounded-md bg-white px-3 py-1.5 text-sm font-medium text-[var(--color-ink)] ring-1 ring-inset ring-[var(--color-line)] hover:bg-slate-50"
          >
            {secondaryAction.label}
          </Link>
        ) : null}
      </div>
    </article>
  );
}
