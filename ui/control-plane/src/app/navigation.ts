// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import {
  Boxes,
  Database,
  GitBranch,
  LayoutDashboard,
  LineChart,
  Send,
  Settings,
  ShieldCheck,
  Workflow,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { ROUTES } from "./routePaths";

export interface NavigationItem {
  id: string;
  label: string;
  path: string;
  icon: LucideIcon;
  /** Visible but not navigable in V0. */
  comingLater?: boolean;
}

/** Locked V0 sitemap order. External dashboards are never top-level items. */
export const navigationItems: NavigationItem[] = [
  { id: "overview", label: "Overview", path: ROUTES.overview, icon: LayoutDashboard },
  { id: "models-mcp", label: "Models & MCP", path: ROUTES.modelsMcp, icon: Boxes },
  {
    id: "pipeline-designer",
    label: "Pipeline Designer",
    path: ROUTES.pipelineDesigner,
    icon: Workflow,
  },
  {
    id: "data-services",
    label: "Data Services",
    path: ROUTES.dataServices,
    icon: Database,
  },
  {
    id: "distributed-execution",
    label: "Distributed Execution",
    path: ROUTES.distributedExecution,
    icon: GitBranch,
  },
  {
    id: "observability",
    label: "Observability",
    path: ROUTES.observability,
    icon: LineChart,
  },
  {
    id: "configuration",
    label: "Configuration",
    path: ROUTES.configuration,
    icon: Settings,
  },
  {
    id: "access-control",
    label: "Access Control",
    path: ROUTES.accessControl,
    icon: ShieldCheck,
    comingLater: true,
  },
  {
    id: "publishing",
    label: "Publishing",
    path: ROUTES.publishing,
    icon: Send,
    comingLater: true,
  },
];
