# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# METADATA
# title: MCP servers receive only their own secrets
# description: |
#   The MCP servers name the settings they read instead of taking the whole .env (env_file), and none receives a
#   secret meant for another: media-processing, which parses untrusted media, holds no database password and no
#   search key, media-curation no gateway key, and none of them the LiteLLM master key.
# custom:
#   id: IMF-0003
#   avd_id: IMF-0003
#   severity: HIGH
#   short_code: compose-secrets
#   recommended_action: Name the setting in the service's environment (`NAME:`) instead.
#   input:
#     selector:
#       - type: yaml
package user.imf.compose_secrets

import rego.v1

forbidden := {
	"media-processing": {"POSTGRES_PASSWORD", "PGPASSWORD", "PGVECTOR_PASSWORD", "LITELLM_API_KEY", "LITELLM_MASTER_KEY"},
	"media-curation": {"LITELLM_API_KEY", "MEDIA_MCP_INFERENCE_API_KEY", "LITELLM_MASTER_KEY"},
	"video-curation-search": {"MEDIA_MCP_INFERENCE_API_KEY", "LITELLM_MASTER_KEY"},
}

deny contains result.new(sprintf("MCP service %q takes a whole env_file", [name]), {}) if {
	some name, svc in input.services
	forbidden[name]
	svc.env_file
}

# A name (`SECRET:`) or a value (`X: ${SECRET}`), in the mapping or the list form of environment.
deny contains result.new(sprintf("MCP service %q receives %s", [name, secret]), {}) if {
	some name, svc in input.services
	some key, value in object.get(svc, "environment", {})
	some secret in object.get(forbidden, name, set())
	regex.match(sprintf(`(^|[^A-Z0-9_])%s([^A-Z0-9_]|$)`, [secret]), sprintf("%v %v", [key, value]))
}
