import { mockIntegrations } from "../../mocks/integrations";
import { mockReadiness } from "../../mocks/readiness";
import type { PlatformService } from "../../services/serviceContracts";
import { respond } from "./mockLatency";

export const mockPlatformProvider: PlatformService = {
  getIntegrations: () => respond(mockIntegrations),
  getServiceReadiness: () => respond(mockReadiness),
};
