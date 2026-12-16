// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { ExternalLink } from "lucide-react";
import { getIntegrationUrl } from "../config/runtimeConfig";
import type { IntegrationUrlKey } from "../types/integration";

interface ExternalLinkButtonProps {
  label: string;
  /** URL is always resolved through runtimeConfig, never hardcoded. */
  urlKey?: IntegrationUrlKey;
  variant?: "primary" | "secondary";
  /** Explanation shown when the destination is not configured. */
  unconfiguredHint?: string;
}

export function ExternalLinkButton({
  label,
  urlKey,
  variant = "primary",
  unconfiguredHint = "Not configured",
}: ExternalLinkButtonProps) {
  const baseUrl = getIntegrationUrl(urlKey);
  // The LiteLLM URL is also the API base for the proxy; its dashboard is under /ui.
  const url = baseUrl && urlKey === "litellmUrl" ? `${baseUrl.replace(/\/+$/, "")}/ui` : baseUrl;

  const base = "inline-flex items-center gap-2 rounded-md px-3 py-1.5 text-sm font-medium transition-colors";
  const enabledStyle =
    variant === "primary"
      ? "bg-[var(--color-brand)] text-white hover:bg-[var(--color-brand-strong)]"
      : "bg-white text-[var(--color-ink)] ring-1 ring-inset ring-[var(--color-line)] hover:bg-slate-50";

  if (!url) {
    return (
      <span className="inline-flex items-center gap-2">
        <button
          type="button"
          disabled
          className={`${base} cursor-not-allowed bg-slate-100 text-slate-400 ring-1 ring-inset ring-slate-200`}
          aria-disabled="true"
        >
          <ExternalLink size={15} aria-hidden="true" />
          {label}
        </button>
        <span className="text-xs text-[var(--color-ink-muted)]">{unconfiguredHint}</span>
      </span>
    );
  }

  return (
    <a href={url} target="_blank" rel="noreferrer noopener" className={`${base} ${enabledStyle}`}>
      <ExternalLink size={15} aria-hidden="true" />
      {label}
      <span className="sr-only"> (opens in a new tab)</span>
    </a>
  );
}
