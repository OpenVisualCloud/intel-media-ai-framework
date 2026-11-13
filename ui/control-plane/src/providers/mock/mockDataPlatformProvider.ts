import { mockDataAdminIntegrations, mockDataServices } from "../../mocks/dataServices";
import type { DataPlatformService } from "../../services/serviceContracts";
import { respond } from "./mockLatency";

export const mockDataPlatformProvider: DataPlatformService = {
  getDataServices: () => respond(mockDataServices),
  getAdminIntegrations: () => respond(mockDataAdminIntegrations),
};
