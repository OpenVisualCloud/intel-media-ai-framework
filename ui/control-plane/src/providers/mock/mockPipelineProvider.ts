import { shownOnPlatform } from "../../config/platformVisibility";
import { mockDesigners, mockPipelineRegistryPlaceholder } from "../../mocks/pipelines";
import type { PipelineService } from "../../services/serviceContracts";
import { respond } from "./mockLatency";

export const mockPipelineProvider: PipelineService = {
  getDesigners: () => respond(mockDesigners.filter(shownOnPlatform)),
  getRegistryPlaceholder: () => respond(mockPipelineRegistryPlaceholder),
};
