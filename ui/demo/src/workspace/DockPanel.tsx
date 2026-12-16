// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { ReactNode } from "react";

export type DockPanelProps = {
  id: string;
  title: string;
  icon?: ReactNode;
  children: ReactNode;
};

/**
 * A reusable frame around an existing section. It declares the panel's id and
 * title to DockWorkspace and provides consistent sizing and overflow handling.
 * It holds no business logic and knows nothing about the docking library.
 */
export default function DockPanel({ children }: DockPanelProps) {
  return (
    <div className="flex h-full min-h-0 min-w-0 flex-col overflow-hidden bg-white">
      <div className="min-h-0 min-w-0 flex-1 overflow-auto">{children}</div>
    </div>
  );
}
