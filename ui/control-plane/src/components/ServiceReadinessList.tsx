// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { ServiceReadiness } from "../types/integration";
import { StatusBadge } from "./StatusBadge";

interface ServiceReadinessListProps {
  items: ServiceReadiness[];
  /** Show the category column. Disabled on narrow embedded lists. */
  showCategory?: boolean;
}

/** Component-level health overview. Not an external navigation surface. */
export function ServiceReadinessList({ items, showCategory = true }: ServiceReadinessListProps) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[36rem] border-collapse text-sm">
        <thead>
          <tr className="border-b border-[var(--color-line)] text-left text-xs uppercase tracking-wide text-[var(--color-ink-muted)]">
            <th scope="col" className="px-5 py-2 font-medium">
              Component
            </th>
            {showCategory ? (
              <th scope="col" className="px-5 py-2 font-medium">
                Category
              </th>
            ) : null}
            <th scope="col" className="px-5 py-2 font-medium">
              Status
            </th>
            <th scope="col" className="px-5 py-2 font-medium">
              Summary
            </th>
          </tr>
        </thead>
        <tbody>
          {items.map((item) => (
            <tr key={item.id} className="border-b border-[var(--color-line)] last:border-b-0 align-top">
              <th scope="row" className="px-5 py-3 text-left font-medium text-[var(--color-ink)]">
                {item.name}
              </th>
              {showCategory ? <td className="px-5 py-3 text-[var(--color-ink-muted)]">{item.category}</td> : null}
              <td className="px-5 py-3">
                <StatusBadge status={item.status} size="sm" />
              </td>
              <td className="px-5 py-3 text-[var(--color-ink-muted)]">
                {item.summary}
                {item.details ? <span className="mt-1 block text-xs">{item.details}</span> : null}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
