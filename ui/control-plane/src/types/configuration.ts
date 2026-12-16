// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { IntegrationUrlKey } from "./integration";

export type ComponentEnablementState =
  "enabled" | "disabled" | "external" | "unavailable" | "not-configured" | "unknown";

export interface DeploymentProfile {
  environmentName: string;
  deploymentMode: string;
  configurationSource: string;
  /** Omitted when the provider has no represented value. Never invented. */
  lastAppliedState?: string;
}

export interface ComponentEnablement {
  id: string;
  name: string;
  state: ComponentEnablementState;
  note?: string;
}

export interface IntegrationEndpoint {
  id: string;
  name: string;
  urlKey: IntegrationUrlKey;
}

/** References only. No secret values may ever be represented here. */
export interface CredentialReference {
  id: string;
  service: string;
  configured: boolean;
  sourceType: string;
  referenceName?: string;
}

export interface SourceFilePreview {
  id: string;
  fileName: string;
  purpose: string;
  /** Files are never read or written by the UI. */
  status: "planned" | "referenced";
}

export interface ConfigurationPreview {
  readOnly: true;
  profile: DeploymentProfile;
  components: ComponentEnablement[];
  endpoints: IntegrationEndpoint[];
  credentials: CredentialReference[];
  sourceFiles: SourceFilePreview[];
  installationNote: string;
}
