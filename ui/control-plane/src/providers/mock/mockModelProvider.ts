import { mockGateway, mockMcpSummary, mockModels } from "../../mocks/models";
import type { ModelService } from "../../services/serviceContracts";
import { respond } from "./mockLatency";

export const mockModelProvider: ModelService = {
  getGateway: () => respond(mockGateway),
  getModels: () => respond(mockModels),
  getMcpSummary: () => respond(mockMcpSummary),
};
