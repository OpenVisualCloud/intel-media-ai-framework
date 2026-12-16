// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { ReactNode } from "react";

interface EmptyStateProps {
  title: string;
  description: string;
  action?: ReactNode;
}

/** Purposeful explanation for capabilities that are not yet available. */
export function EmptyState({ title, description, action }: EmptyStateProps) {
  return (
    <div className="rounded-md border border-dashed border-[var(--color-line)] bg-slate-50/60 px-5 py-8 text-center">
      <p className="text-sm font-medium text-[var(--color-ink)]">{title}</p>
      <p className="mx-auto mt-1 max-w-xl text-sm text-[var(--color-ink-muted)]">{description}</p>
      {action ? <div className="mt-4 flex justify-center">{action}</div> : null}
    </div>
  );
}
