# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# METADATA
# title: Compose services keep the stack's network segmentation
# description: |
#   db-net (PostgreSQL, Redis) and model-net (the model servers) are internal networks: what joins them has no
#   route out. Only the services listed below may join them, whatever key a file gives the network, and the model
#   servers join model-net and nothing else, so only LiteLLM reaches them.
# custom:
#   id: IMF-0002
#   avd_id: IMF-0002
#   severity: HIGH
#   short_code: compose-networks
#   recommended_action: See the network section of docs/security.md.
#   input:
#     selector:
#       - type: yaml
package user.imf.compose_networks

import rego.v1

may_join := {
	"db-net": {
		"postgres", "redis", "litellm", "video-curation-search", "video-curation-search-schema", "media-curation",
		"pgadmin", "demo-ui", "flowise", "langfuse-web", "langfuse-worker",
	},
	"model-net": {"litellm"},
}

model_server(name) if regex.match(`^(vllm-.+|florence2-base)$`, name)

# A file's declaration of a network; {} for the short form (`db-net:`, which is null) or none at all.
declared(key) := net if {
	net := object.get(object.get(input, "networks", {}), key, null)
	is_object(net)
}

declared(key) := {} if not is_object(object.get(object.get(input, "networks", {}), key, null))

# The segment a file's network key stands for: by its Docker name (name:) when it has one, else by the key.
segment(key) := s if {
	docker_name := object.get(declared(key), "name", key)
	some s in object.keys(may_join)
	docker_name in {s, concat("", ["docker_", s])}
}

joined(svc) := {segment(k) | some k in svc.networks} if is_array(svc.networks)

joined(svc) := {segment(k) | some k, _ in svc.networks} if is_object(svc.networks)

joined(svc) := set() if not svc.networks

deny contains result.new(sprintf("network %q is not internal (internal: true)", [key]), {}) if {
	some key, _ in object.get(input, "networks", {})
	segment(key)
	not object.get(declared(key), "external", false)
	not object.get(declared(key), "internal", false)
}

deny contains result.new(sprintf("service %q joins %s, which it may not", [name, seg]), {}) if {
	some name, svc in input.services
	some seg in joined(svc)
	not name in may_join[seg]
	not model_server(name)
}

deny contains result.new(sprintf("model server %q must join model-net and nothing else", [name]), {}) if {
	some name, svc in input.services
	model_server(name)
	not model_net_only(svc)
}

model_net_only(svc) if {
	is_array(svc.networks)
	count(svc.networks) == 1
	segment(svc.networks[0]) == "model-net"
}

model_net_only(svc) if {
	is_object(svc.networks)
	count(svc.networks) == 1
	some k, _ in svc.networks
	segment(k) == "model-net"
}
