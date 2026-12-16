// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { shownOnPlatform } from "../../config/platformVisibility";
import { runtimeConfig } from "../../config/runtimeConfig";
import {
  mockComponentEnablement,
  mockConfigurationSource,
  mockCredentialReferences,
  mockDeploymentMode,
  mockInstallationNote,
  mockIntegrationEndpoints,
  mockSourceFiles,
} from "../../mocks/configuration";
import type { ConfigurationPreview } from "../../types/configuration";
import type { ConfigurationService } from "../../services/serviceContracts";
import { respond } from "./mockLatency";

export const mockConfigurationProvider: ConfigurationService = {
  getConfigurationPreview: () => {
    const preview: ConfigurationPreview = {
      readOnly: true,
      profile: {
        environmentName: runtimeConfig.app.environmentName,
        deploymentMode: mockDeploymentMode,
        configurationSource: mockConfigurationSource,
      },
      components: mockComponentEnablement.filter(shownOnPlatform),
      endpoints: mockIntegrationEndpoints.filter(shownOnPlatform),
      credentials: mockCredentialReferences.filter(shownOnPlatform),
      sourceFiles: mockSourceFiles.filter(shownOnPlatform),
      installationNote: mockInstallationNote,
    };
    return respond(preview);
  },
};
