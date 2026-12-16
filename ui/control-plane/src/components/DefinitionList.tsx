// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { ReactNode } from "react";

export interface DefinitionItem {
  label: string;
  value: ReactNode;
  hint?: string;
}

interface DefinitionListProps {
  items: DefinitionItem[];
  columns?: 1 | 2 | 3;
}

/** Read-only key/value presentation used by summary and preview sections. */
export function DefinitionList({ items, columns = 2 }: DefinitionListProps) {
  const columnClass =
    columns === 1 ? "sm:grid-cols-1" : columns === 3 ? "sm:grid-cols-2 lg:grid-cols-3" : "sm:grid-cols-2";

  return (
    <dl className={`grid gap-4 ${columnClass}`}>
      {items.map((item) => (
        <div key={item.label}>
          <dt className="text-xs uppercase tracking-wide text-[var(--color-ink-muted)]">{item.label}</dt>
          <dd className="mt-1 text-sm text-[var(--color-ink)]">{item.value}</dd>
          {item.hint ? <p className="mt-1 text-xs text-[var(--color-ink-muted)]">{item.hint}</p> : null}
        </div>
      ))}
    </dl>
  );
}
