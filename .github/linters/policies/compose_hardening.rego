# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# METADATA
# title: Compose services run with the stack's hardening baseline
# description: |
#   Every service that defines an image or a build runs as a non-root user, drops all capabilities, cannot gain
#   privileges, has a read-only root filesystem, has PID and memory limits, and uses a tagged image. No service,
#   overlays included, may weaken that: no root user, added capability, privileged mode, host namespace, Docker
#   socket or host root mount, unlimited limit, tmpfs without nosuid/nodev and an explicit noexec or exec, or port
#   published beyond loopback. The user checked is the one the file sets by default; installation.sh supplies its own.
# custom:
#   id: IMF-0001
#   avd_id: IMF-0001
#   severity: HIGH
#   short_code: compose-hardening
#   recommended_action: Start from the x-hardening block at the top of the Compose file (docs/security.md).
#   input:
#     selector:
#       - type: yaml
package user.imf.compose_hardening

import rego.v1

# Every service, overlays included: nothing may weaken the baseline.
any_service contains [name, svc] if {
	some name, svc in input.services
	is_object(svc)
}

# Services that define a container: they must carry the baseline.
containers contains [name, svc] if {
	some [name, svc] in any_service
	container(svc)
}

container(svc) if {
	some key in ["image", "build"]
	svc[key]
}

# A baseline key is checked on a container, and on an overlay that sets it (Compose's !reset reads as [] or "null").
checked(svc, _) if container(svc)

checked(svc, key) if key in object.keys(svc)

# Values that leave a limit off, or reset it.
unlimited := {"", "0", "-1", "null"}

# The value Compose uses when the variables are unset: ${VAR:-default} -> default, ${VAR} -> "".
resolved(value) := regex.replace(
	regex.replace(sprintf("%v", [value]), `\$\{[A-Za-z_][A-Za-z0-9_]*:?-([^}]*)\}`, "$1"),
	`\$\{[^}]*\}`, "",
)

problem(name, text) := result.new(sprintf("service %q %s", [name, text]), {})

# --- what a container must have ---

deny contains problem(name, "sets no user") if {
	some [name, svc] in containers
	not svc.user
}

deny contains problem(name, "does not drop all capabilities (cap_drop: [ALL])") if {
	some [name, svc] in any_service
	checked(svc, "cap_drop")
	not "ALL" in object.get(svc, "cap_drop", [])
}

deny contains problem(name, "can gain privileges (security_opt: no-new-privileges:true)") if {
	some [name, svc] in any_service
	checked(svc, "security_opt")
	not "no-new-privileges:true" in object.get(svc, "security_opt", [])
}

deny contains problem(name, "has a writable root filesystem (read_only: true)") if {
	some [name, svc] in any_service
	checked(svc, "read_only")
	not svc.read_only == true
}

deny contains problem(name, "has no PID limit (pids_limit)") if {
	some [name, svc] in containers
	not svc.pids_limit
	not svc.deploy.resources.limits.pids
}

deny contains problem(name, "has no memory limit (mem_limit)") if {
	some [name, svc] in containers
	not svc.mem_limit
	not svc.deploy.resources.limits.memory
}

deny contains problem(name, sprintf("uses an image without a tag %q", [svc.image])) if {
	some [name, svc] in containers
	image := resolved(svc.image)
	not contains(image, "@sha256:")
	not regex.match(`:[^/:]+$`, image)
}

# --- what no service may do ---

deny contains problem(name, sprintf("runs as root (user %q)", [svc.user])) if {
	some [name, svc] in any_service
	svc.user
	split(resolved(svc.user), ":")[0] in {"", "0", "root", "null"}
}

# SYS_NICE lets a CPU-pinned vLLM engine bind its memory to its NUMA node; nothing else is added.
deny contains problem(name, sprintf("adds capability %q", [cap])) if {
	some [name, svc] in any_service
	some cap in object.get(svc, "cap_add", [])
	not cap == "SYS_NICE"
}

deny contains problem(name, "adds SYS_NICE, which only a vLLM engine may") if {
	some [name, svc] in any_service
	"SYS_NICE" in object.get(svc, "cap_add", [])
	not startswith(name, "vllm-")
}

deny contains problem(name, sprintf("weakens its confinement (security_opt %q)", [opt])) if {
	some [name, svc] in any_service
	some opt in object.get(svc, "security_opt", [])
	regex.match(`^(seccomp|apparmor)[:=]unconfined$|^label[:=]disable$|^no-new-privileges[:=]false$`, opt)
}

deny contains problem(name, "is privileged") if {
	some [name, svc] in any_service
	svc.privileged == true
}

deny contains problem(name, sprintf("shares the host's %s namespace", [key])) if {
	some [name, svc] in any_service
	some key in ["network_mode", "pid", "ipc", "uts", "userns_mode", "cgroup"]
	startswith(sprintf("%v", [object.get(svc, key, "")]), "host")
}

# Another container's network namespace brings its networks, past the segmentation rules.
deny contains problem(name, sprintf("shares another container's network (network_mode: %v)", [svc.network_mode])) if {
	some [name, svc] in any_service
	regex.match(`^(service|container):`, sprintf("%v", [svc.network_mode]))
}

# The Docker socket, or a host directory that holds it.
deny contains problem(name, sprintf("mounts %q from the host", [volume_source(volume)])) if {
	some [name, svc] in any_service
	some volume in object.get(svc, "volumes", [])
	sensitive(volume_source(volume))
}

# The rootless Docker socket's directory, written as a variable.
deny contains problem(name, sprintf("mounts %v from the host", [volume])) if {
	some [name, svc] in any_service
	some volume in object.get(svc, "volumes", [])
	contains(sprintf("%v", [volume]), "XDG_RUNTIME_DIR")
}

volume_source(volume) := split(resolved(volume), ":")[0] if is_string(volume)

volume_source(volume) := resolved(object.get(volume, "source", "")) if is_object(volume)

sensitive(source) if contains(source, "docker.sock")

sensitive(source) if source == "/"

sensitive(source) if trim_suffix(source, "/") in {"/run", "/var/run"}

sensitive(source) if startswith(source, "/run/user/")

deny contains problem(name, sprintf("has no PID limit (%v)", [limit])) if {
	some [name, svc] in any_service
	some limit in [object.get(svc, "pids_limit", 1), object.get(svc, ["deploy", "resources", "limits", "pids"], 1)]
	not_positive(limit)
}

deny contains problem(name, sprintf("has no memory limit (%v)", [limit])) if {
	some [name, svc] in any_service
	some limit in [object.get(svc, "mem_limit", "1g"), object.get(svc, ["deploy", "resources", "limits", "memory"], "1g")]
	not_positive(limit)
}

not_positive(limit) if resolved(limit) in unlimited

not_positive(limit) if {
	is_number(limit)
	limit <= 0
}

deny contains problem(name, sprintf("has a tmpfs %q without %s", [mount, flag])) if {
	some [name, svc] in any_service
	some mount in tmpfs_mounts(svc)
	some flag in ["nosuid", "nodev"]
	not flag in tmpfs_options(mount)
}

# Docker mounts tmpfs noexec unless told exec, so an entry that names neither reads as executable when it is not.
deny contains problem(name, sprintf("has a tmpfs %q that states neither noexec nor exec", [mount])) if {
	some [name, svc] in any_service
	some mount in tmpfs_mounts(svc)
	count({"noexec", "exec"} & tmpfs_options(mount)) == 0
}

tmpfs_mounts(svc) := [svc.tmpfs] if is_string(svc.tmpfs)

tmpfs_mounts(svc) := object.get(svc, "tmpfs", []) if not is_string(svc.tmpfs)

tmpfs_options(mount) := {opt | some opt in split(split(resolved(mount), ":")[1], ",")} if contains(resolved(mount), ":")

tmpfs_options(mount) := set() if not contains(resolved(mount), ":")

# Short syntax, a bare port number included (Compose publishes that on every interface).
deny contains problem(name, sprintf("publishes %q beyond loopback", [port])) if {
	some [name, svc] in any_service
	some port in object.get(svc, "ports", [])
	not is_object(port)
	not regex.match(`^(127\.0\.0\.1|\[::1\]):`, resolved(port))
}

deny contains problem(name, sprintf("publishes port %v beyond loopback", [port.target])) if {
	some [name, svc] in any_service
	some port in object.get(svc, "ports", [])
	is_object(port)
	not object.get(port, "host_ip", "") in {"127.0.0.1", "::1"}
}

deny contains problem(name, sprintf("uses a floating image tag %q", [svc.image])) if {
	some [name, svc] in any_service
	endswith(resolved(svc.image), ":latest")
}
