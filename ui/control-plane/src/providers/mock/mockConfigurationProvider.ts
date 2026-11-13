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
      components: mockComponentEnablement,
      endpoints: mockIntegrationEndpoints,
      credentials: mockCredentialReferences,
      sourceFiles: mockSourceFiles,
      installationNote: mockInstallationNote,
    };
    return respond(preview);
  },
};
