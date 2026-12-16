// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { ReactNode } from "react";

interface PageHeaderProps {
  title: string;
  /** One sentence describing the purpose of the page. */
  purpose: string;
  actions?: ReactNode;
  status?: ReactNode;
}

export function PageHeader({ title, purpose, actions, status }: PageHeaderProps) {
  return (
    <header className="flex flex-wrap items-start justify-between gap-4 border-b border-[var(--color-line)] pb-5">
      <div>
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-xl font-semibold text-[var(--color-ink)]">{title}</h1>
          {status}
        </div>
        <p className="mt-1 max-w-3xl text-sm text-[var(--color-ink-muted)]">{purpose}</p>
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
    </header>
  );
}
