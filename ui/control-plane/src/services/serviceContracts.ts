// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { IntegrationCardModel, ServiceReadiness } from "../types/integration";
import type { GatewaySummary, McpSummary, ModelSummary } from "../types/model";
import type { DesignerIntegration, PipelineRegistryPlaceholder } from "../types/pipeline";
import type { DataAdminIntegration, DataServiceSummary } from "../types/dataService";
import type { RayClusterSummary } from "../types/ray";
import type { AdvancedComponent, ObservabilityIntegration } from "../types/observability";
import type { ConfigurationPreview } from "../types/configuration";

/**
 * Domain service contracts consumed by pages.
 *
 * `createServices.ts` binds either the live HTTP providers or the simulated
 * mock providers. Pages depend only on these contracts.
 */

export interface PlatformService {
  getIntegrations(): Promise<IntegrationCardModel[]>;
  getServiceReadiness(): Promise<ServiceReadiness[]>;
}

export interface ModelService {
  getGateway(): Promise<GatewaySummary>;
  getModels(): Promise<ModelSummary[]>;
  getMcpSummary(): Promise<McpSummary>;
}

export interface PipelineService {
  getDesigners(): Promise<DesignerIntegration[]>;
  getRegistryPlaceholder(): Promise<PipelineRegistryPlaceholder>;
}

export interface DataPlatformService {
  getDataServices(): Promise<DataServiceSummary[]>;
  getAdminIntegrations(): Promise<DataAdminIntegration[]>;
}

export interface RayService {
  getClusterSummary(): Promise<RayClusterSummary>;
}

export interface ObservabilityService {
  getObservabilityIntegrations(): Promise<ObservabilityIntegration[]>;
  getAdvancedComponents(): Promise<AdvancedComponent[]>;
}

export interface ConfigurationService {
  getConfigurationPreview(): Promise<ConfigurationPreview>;
}

export interface Services {
  platform: PlatformService;
  models: ModelService;
  pipelines: PipelineService;
  dataPlatform: DataPlatformService;
  ray: RayService;
  observability: ObservabilityService;
  configuration: ConfigurationService;
}
