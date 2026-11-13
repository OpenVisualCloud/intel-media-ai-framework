import { mockDesigners, mockPipelineRegistryPlaceholder } from "../../mocks/pipelines";
import type { PipelineService } from "../../services/serviceContracts";
import { respond } from "./mockLatency";

export const mockPipelineProvider: PipelineService = {
  getDesigners: () => respond(mockDesigners),
  getRegistryPlaceholder: () => respond(mockPipelineRegistryPlaceholder),
};
