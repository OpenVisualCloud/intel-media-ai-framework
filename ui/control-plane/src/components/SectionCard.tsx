// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { ReactNode } from "react";

interface SectionCardProps {
  title: string;
  description?: string;
  actions?: ReactNode;
  footer?: ReactNode;
  children: ReactNode;
  /** Removes inner padding for full-bleed tables. */
  bodyPadding?: boolean;
}

export function SectionCard({ title, description, actions, footer, children, bodyPadding = true }: SectionCardProps) {
  return (
    <section className="rounded-lg border border-[var(--color-line)] bg-[var(--color-surface)] shadow-sm">
      <header className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--color-line)] px-5 py-4">
        <div>
          <h2 className="text-base font-semibold text-[var(--color-ink)]">{title}</h2>
          {description ? <p className="mt-1 max-w-3xl text-sm text-[var(--color-ink-muted)]">{description}</p> : null}
        </div>
        {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
      </header>
      <div className={bodyPadding ? "px-5 py-4" : ""}>{children}</div>
      {footer ? (
        <footer className="border-t border-[var(--color-line)] px-5 py-3 text-xs text-[var(--color-ink-muted)]">
          {footer}
        </footer>
      ) : null}
    </section>
  );
}
