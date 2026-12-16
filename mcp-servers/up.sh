#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Bring the MCP servers up on Docker Compose: PostgreSQL with pgvector, video-curation-search,
# media-processing and media-curation. A convenience over plain `docker compose up -d --wait`, which it wraps with the
# one-time host preparation and a generated .env. Safe to re-run.
#
# Usage: ./up.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

while [[ $# -gt 0 ]]; do case $1 in
  -h|--help) sed -n '2,6p' "$0" | sed 's/^# \?//'; exit 0 ;;
  *) echo "unknown option '$1'. Try --help." >&2; exit 2 ;;
esac; done

say() { printf '\033[0;36m[up]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[up]\033[0m %s\n' "$*"; }
die() { printf '\033[0;31m[up]\033[0m %s\n' "$*" >&2; exit 2; }

# Who holds a port, as `users:(("name",pid=N,...))` — empty when nothing does.
port_owner() { ss -ltnpH "sport = :$1" 2>/dev/null | sed 's/.*users://;q'; }
# The host ports this project publishes: not ports to dodge, since it is about to reuse them.
our_published_ports() {
  docker compose ps --format json 2>/dev/null |
    python3 -c 'import json,sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    row = json.loads(line)
    for item in (row.get("Publishers") or []):
        port = item.get("PublishedPort")
        if port:
            print(port)' 2>/dev/null | sort -u
}
# The first port at or above $1 that nothing else holds, so a contested default is not your problem.
# The query has to fail loudly: `set -e` is suppressed inside the command substitution below, so an
# unreachable daemon would otherwise read as "this project publishes nothing", and every port it
# already serves on would then look like somebody else's.
next_free_port() {
  local p=$1 ours
  ours=$(our_published_ports) ||
    die "cannot ask Docker which ports this project already publishes, so choosing one would be a
       guess. Start the daemon, or add yourself to the docker group, then run this again."
  while [[ -n $(port_owner "$p") ]] && ! grep -qx "$p" <<<"$ours"; do p=$((p + 1)); done
  printf '%s' "$p"
}
# Refuse before starting anything: Compose only notices a taken port when it reaches that service, by
# which point the others are up and the message is far from the cause.
require_port() {
  local port=$1 service=$2 variable=$3 owner
  # An empty port is a failed read of `.env`, not a free port: `ss "sport = :"` matches every listener
  # on the host, so the first one would be reported as the culprit.
  if [[ -z $port ]]; then
    die "$variable has no value in .env, so the port $service publishes is unknown. Set it there, or
       delete .env and let this run write a new one."
  fi
  owner=$(port_owner "$port")
  [[ -z $owner ]] && return 0
  docker compose ps --status running --services 2>/dev/null | grep -qx "$service" && return 0
  die "port $port, which $service publishes, is already in use by:
         $owner
       Set $variable in .env to a free port, or stop that process, then run this again."
}
# One name=value in an env file, whatever the value contains, in the place the name already occupies.
# Not `sed`: an `&` in a replacement stands for the whole match, so a gateway URL carrying
# `?api-version=2024&deployment=x` would be spliced into the line it replaces. The value travels
# through the environment because awk expands escapes in a `-v` assignment. Appends when the name is
# absent, which covers the names `.env.example` ships commented out, and drops a later duplicate.
set_env_value() {
  local file=$1 name=$2 value=$3 edited
  edited=$(mktemp "$file.edit.XXXXXX")
  VALUE=$value awk -v name="$name" '
    index($0, name "=") == 1 {
      if (!replaced) { print name "=" ENVIRON["VALUE"]; replaced = 1 }
      next
    }
    { print }
    END { if (!replaced) print name "=" ENVIRON["VALUE"] }
  ' "$file" > "$edited"
  chmod --reference="$file" "$edited"
  mv -f "$edited" "$file"
}
# Serialised, because two runs in one directory would otherwise write two different Postgres
# passwords and start one set of containers against the other's database. Best effort: without
# `flock` there is no locking.
if command -v flock >/dev/null; then
  exec 9>.up.lock
  flock -n 9 || die "another up.sh is already running in this directory. Wait for it to finish."
fi


# The one host step: the image installs from a hash-verified wheelhouse with no network during the
# build, so the build cannot produce it (see media-processing/README.md).
#
# An empty, partial and outdated wheelhouse must each be told apart from a ready one, and the
# directory merely existing says none of that. Preparation therefore stamps the wheelhouse with a
# digest of the manifests it downloaded from, and this checks the stamp. A wheelhouse without a stamp
# is prepared again, and the build still gets its chance if that fails.
wheelhouse_needs_preparing() {
  local wheelhouse=media-processing/.wheels
  compgen -G "$wheelhouse/*.whl" >/dev/null || return 0
  [[ -f $wheelhouse/.manifest-digest ]] || return 0
  local recorded current
  recorded=$(<"$wheelhouse/.manifest-digest")
  current=$(cat media-processing/requirements-deploy.txt \
                media-processing/requirements-build.txt | sha256sum)
  [[ $recorded == "$current" ]] && return 1
  say "the pinned dependencies have changed since the wheelhouse was downloaded"
  return 0
}
if wheelhouse_needs_preparing; then
  say "preparing the wheelhouse (one time)"
  if ! make -C media-processing prepare-python-wheels-container; then
    compgen -G 'media-processing/.wheels/*.whl' >/dev/null ||
      die "the wheelhouse could not be downloaded and there is none to build from. The build installs
       with no network, so it cannot recover from this. Fix the network or the proxy (see
       media-processing/README.md), then run this again."
    warn "the wheelhouse could not be downloaded, so the build will use the wheels already there."
    warn "  If it fails with 'No matching distribution found', those are incomplete or out of date and"
    warn "  the download has to succeed first."
  fi
fi

# The container user inverts with the daemon's mode; the server refuses to start on the wrong one.
if [[ ! -f .env ]]; then
  # Postgres reads its password once, at initialisation, so a volume from an earlier .env still wants
  # the old one and the schema job would fail with a bare exit 2. Checked before writing, because
  # refusing afterwards would leave the new password on disk for the next run to pass over.
  # Assigned, not tested inline: `[[ -n $(...) ]]` discards the exit status, so an unreachable daemon
  # would read as "no volume exists" and skip the guard in exactly the situation it exists for.
  existing_volumes=$(docker volume ls -q --filter name=_pgvector-data) ||
    die "cannot reach the Docker daemon, so whether an earlier database is still here is unknown, and
       writing a new password would strand it. Start the daemon, or add yourself to the docker group,
       then run this again."
  if [[ -n $existing_volumes ]]; then
    die "a pgvector volume exists, holding the password from an earlier .env that is now gone.
       Discard that database and start clean:
         docker compose down -v
       then run this again."
  fi
  say "writing .env"
  # Assembled under a temporary name and renamed when complete, because everything downstream treats an
  # `.env` that exists as one that was finished. A failure part-way (`acquisition.identity` refusing to
  # guess a `--user` value is the likeliest) must not leave a half-written file behind, or the next run
  # would proceed with the example uid and a password Postgres then keeps for the life of the volume. Mode 0600
  # because it holds that password and any key carried over below.
  draft=$(mktemp .env.draft.XXXXXX)
  trap 'rm -f -- "$draft" ${local_draft:+"$local_draft"}' EXIT
  cp .env.example "$draft"
  chmod 600 "$draft"
  ident=$(cd media-processing && python3 -m acquisition.identity)
  # Carry the endpoint and proxy over rather than discarding them: without them caption_image and
  # transcribe_audio are not registered, and a caller then blames a server that never saw its request.
  seeded=()
  for name in MEDIA_MCP_INFERENCE_BASE_URL MEDIA_MCP_INFERENCE_API_KEY \
              MEDIA_MCP_INFERENCE_VISION_MODEL MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL \
              MEDIA_MCP_INFERENCE_VISION_PROFILES MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILES \
              MEDIA_MCP_INFERENCE_TIMEOUT_SECONDS LITELLM_BASE_URL LITELLM_API_KEY \
              http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; do
    # The shell first, then .env.local — a terminal that never sourced a login profile has neither.
    value=${!name:-}
    [[ -z $value && -f .env.local ]] && value=$(sed -n "s/^$name=//p" .env.local | tail -1)
    [[ -z $value ]] && continue
    # Set by name rather than substituted in place, because some of these ship commented out in
    # `.env.example` and a substitution would match nothing yet still report the value as carried over.
    set_env_value "$draft" "$name" "$value"
    seeded+=("$name")
  done
  # Merged, not replaced: the shipped value names the compose services and a shell copy may not.
  for name in no_proxy NO_PROXY; do
    extra=${!name:-}
    [[ -z $extra ]] && continue
    current=$(sed -n "s/^$name=//p" "$draft" | tail -1)
    for host in ${extra//,/ }; do
      [[ ",$current," == *",$host,"* ]] || current="$current,$host"
    done
    set_env_value "$draft" "$name" "$current"
  done
  if [[ ${#seeded[@]} -gt 0 ]]; then
    say "carried over: ${seeded[*]}"
    # Persisted so deleting .env cannot lose them: gitignored, and a second copy of a secret, which is
    # the price of surviving `rm .env`. Written through a temporary name as well, because truncating the
    # existing copy first would destroy the only surviving copy of a key if the run then failed.
    local_draft=$(mktemp .env.local.draft.XXXXXX)
    for name in "${seeded[@]}"; do
      printf '%s=%s\n' "$name" "$(sed -n "s/^$name=//p" "$draft" | tail -1)" >> "$local_draft"
    done
    chmod 600 "$local_draft"
    mv "$local_draft" .env.local
    local_draft=""
  fi

  for pair in VIDEO_SEARCH_PORT:8000 MEDIA_PROCESSING_PORT:8765 MEDIA_CURATION_PORT:8766; do
    variable=${pair%%:*} default=${pair##*:}
    chosen=$(next_free_port "$default")
    [[ $chosen == "$default" ]] && continue
    warn "port $default is taken, so $variable is set to $chosen"
    set_env_value "$draft" "$variable" "$chosen"
  done
  set_env_value "$draft" MEDIA_CONTAINER_UID "${ident%%:*}"
  set_env_value "$draft" MEDIA_CONTAINER_GID "${ident##*:}"
  set_env_value "$draft" POSTGRES_PASSWORD "$(openssl rand -hex 16)"
  # The one step that may create `.env`, and it runs only once every value above is in the draft.
  mv "$draft" .env
  trap - EXIT
fi
# An `.env` that exists is not automatically one that can be used. A hand copy of `.env.example`, or a
# run that died while writing, leaves the example password and uid and no carried-over endpoint.
# Refusing is better than a stack that half works for reasons nothing prints.
[[ -r .env ]] || die ".env exists but cannot be read (mode $(stat -c%a .env), owner $(stat -c%U .env)).
       It holds a password and any endpoint key, so it is written at mode 0600 for the user who ran
       this. Run as that user, or remove it and let this run write a new one."
if grep -Eq '^POSTGRES_PASSWORD=(change-me)?$' .env; then
  die ".env still holds the example's empty (or older placeholder) password, so it came from a hand
       copy of .env.example or from a run that did not finish. Discard the database it would not match and start clean:
         docker compose down -v && rm .env
       then run this again."
fi

mkdir -p media-processing/.workspace/inputs

envval() { sed -n "s/^$1=//p" .env | tail -1; }
require_port "$(envval VIDEO_SEARCH_PORT)" video-curation-search VIDEO_SEARCH_PORT

require_port "$(envval MEDIA_PROCESSING_PORT)" media-processing MEDIA_PROCESSING_PORT
# An .env written before media-curation existed has no port for it; Compose then uses its default.
[[ -n $(envval MEDIA_CURATION_PORT) ]] || set_env_value .env MEDIA_CURATION_PORT 8766
require_port "$(envval MEDIA_CURATION_PORT)" media-curation MEDIA_CURATION_PORT
say "starting pgvector, video-curation-search, media-processing, media-curation"
docker compose up -d --wait
say "ready: search http://localhost:$(envval VIDEO_SEARCH_PORT)/mcp"
say "       media  http://localhost:$(envval MEDIA_PROCESSING_PORT)/mcp"
say "       curate http://localhost:$(envval MEDIA_CURATION_PORT)/mcp"

# A tool exists only where its dependency is configured, so a healthy server says nothing about
# whether it can caption or transcribe. Ask the server which tools it serves.
served=$(curl -sS --noproxy '*' --max-time 20 -X POST "http://localhost:$(envval MEDIA_PROCESSING_PORT)/mcp" \
  -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}' 2>/dev/null || true)
if ! grep -q '"name":"transcribe_audio"' <<<"$served"; then
  warn "transcribe_audio is NOT served, so speech cannot be transcribed."
  # Compose reads only `.env`; `.env.local` is read solely when a new `.env` is written.
  warn "  Add your speech endpoint to mcp-servers/.env, which Compose reads, then run this again:"
  warn "    MEDIA_MCP_INFERENCE_BASE_URL=https://your-gateway/v1"
  warn "    MEDIA_MCP_INFERENCE_API_KEY=..."
  warn "    MEDIA_MCP_INFERENCE_VISION_MODEL=..."
  warn "    MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL=..."
  warn "  The same lines in .env.local outlive a deleted .env, and seed the next one this writes."
fi
