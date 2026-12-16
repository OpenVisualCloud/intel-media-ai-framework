// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { RouteObject } from "react-router-dom";
import { AppShell } from "./AppShell";
import { ROUTES } from "./routePaths";
import { OverviewPage } from "../pages/OverviewPage";
import { ModelsMcpPage } from "../pages/ModelsMcpPage";
import { PipelineDesignerPage } from "../pages/PipelineDesignerPage";
import { DataServicesPage } from "../pages/DataServicesPage";
import { DistributedExecutionPage } from "../pages/DistributedExecutionPage";
import { ObservabilityPage } from "../pages/ObservabilityPage";
import { ConfigurationPage } from "../pages/ConfigurationPage";
import { AccessControlPage } from "../pages/AccessControlPage";
import { PublishingPage } from "../pages/PublishingPage";
import { NotFoundPage } from "../pages/NotFoundPage";

export const routes: RouteObject[] = [
  {
    path: "/",
    element: <AppShell />,
    children: [
      { index: true, element: <OverviewPage /> },
      { path: ROUTES.modelsMcp, element: <ModelsMcpPage /> },
      { path: ROUTES.pipelineDesigner, element: <PipelineDesignerPage /> },
      { path: ROUTES.dataServices, element: <DataServicesPage /> },
      { path: ROUTES.distributedExecution, element: <DistributedExecutionPage /> },
      { path: ROUTES.observability, element: <ObservabilityPage /> },
      { path: ROUTES.configuration, element: <ConfigurationPage /> },
      { path: ROUTES.accessControl, element: <AccessControlPage /> },
      { path: ROUTES.publishing, element: <PublishingPage /> },
      { path: "*", element: <NotFoundPage /> },
    ],
  },
];
