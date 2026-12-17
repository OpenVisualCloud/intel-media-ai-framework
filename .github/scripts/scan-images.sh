#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Scans the container images listed in scan-images.yaml for known vulnerabilities with the repository's pinned
# trivy, and writes the SDL441 (Software Composition Analysis) evidence to a folder outside the repository:
#   summary.md     what was scanned (commit, scanner and database dates, each image's digest), the finding counts,
#                  and the images not scanned with the reason
#   images/        per image: <name>.txt (the report to read), <name>.json (trivy's full report) and
#                  <name>.cdx.json (CycloneDX component list, for the 3rd-party risk assessment and OneBOM)
#   source/        the same for the repository's own dependency files (trivy fs), and the open Dependabot alerts
#   logs/          the build logs
#   bdba/          with --bdba: `docker save` tars of the images marked bdba: true, to upload to BDBA by hand
# and zips everything but bdba/ next to the folder, to attach to the SDL task.
#
# Every severity is reported, unfixed findings included, and .github/linters/.trivyignore is not applied: unlike
# the lint gate (.github/linters/trivy.yaml), the evidence leaves nothing out. Findings never fail the run; a
# build, pull or scan that cannot complete does (exit 1, named at the end of summary.md).
#
# Usage: scan-images.sh [options]
#   --out DIR           the report folder, outside the repository (default ~/sdl441-scans/<date>-<commit>)
#   --only NAME         scan only this build name or image reference (repeatable); skips the source scan
#   --no-build          scan the imf-sca/<name>:<commit> images an earlier run built, without rebuilding
#   --no-pull           scan the external images already pulled, and build on the base images already pulled
#   --include-skipped   scan the skip list too
#   --no-source         skip the repository scan and the Dependabot alerts
#   --bdba              also save the bdba: true images as tars, for BDBA
#
# Needs Docker, jq, python3, and the tools ./check.sh --install-only puts in .tools/bin (trivy, yq). Exporting the
# Dependabot alerts needs the gh CLI, logged in to an account that can read them; without it they are left out.
set -euo pipefail

ROOT=$(git rev-parse --show-toplevel)
CATALOG="$ROOT/.github/scripts/scan-images.yaml"
TRIVY="$ROOT/.tools/bin/trivy"
YQ="$ROOT/.tools/bin/yq"
CACHE="$ROOT/.tools/cache/trivy"

say() { echo "scan-images: $*" >&2; }
die() {
  echo "scan-images: error: $*" >&2
  exit 2
}
usage() { sed -n '/^# Usage:/,/^# Needs/{/^# Needs/d;s/^# \{0,1\}//;p}' "$0"; }

out="" only=() build=yes pull=yes include_skipped=no source_scan=yes bdba=no
while (($#)); do
  case $1 in
    --out) out=${2:?--out needs a folder}; shift ;;
    --only) only+=("${2:?--only needs a name}"); shift ;;
    --no-build) build=no ;;
    --no-pull) pull=no ;;
    --include-skipped) include_skipped=yes ;;
    --no-source) source_scan=no ;;
    --bdba) bdba=yes ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; die "unknown option $1" ;;
  esac
  shift
done
((${#only[@]} == 0)) || source_scan=no

for tool in "$TRIVY" "$YQ"; do
  [ -x "$tool" ] || die "${tool#"$ROOT"/} is not installed; run ./check.sh --install-only"
done
for tool in docker jq python3; do
  command -v "$tool" >/dev/null || die "$tool is not installed"
done
# trivy reads images from the socket DOCKER_HOST names, or the rootful default: name the CLI's own (rootless, say).
if [ -z "${DOCKER_HOST:-}" ]; then
  DOCKER_HOST=$(docker context inspect --format '{{.Endpoints.docker.Host}}') || die "no Docker context"
  export DOCKER_HOST
fi
docker info >/dev/null 2>&1 || die "Docker does not answer on $DOCKER_HOST"

commit=$(git -C "$ROOT" rev-parse HEAD)
short=${commit:0:12}
dirty=""
[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ] || dirty=yes
tag_suffix=$short${dirty:+-dirty}

out=${out:-$HOME/sdl441-scans/$(date +%F)-$tag_suffix}
out=$(realpath -m "$out")
case "$out/" in "$(cd "$ROOT" && pwd -P)/"*) die "--out must be outside the repository: reports are never committed" ;; esac
mkdir -p "$out"
[ -z "$(ls -A "$out")" ] || die "$out is not empty; remove it or pass another --out"
mkdir -p "$out/images" "$out/logs"
# trivy reads trivy.yaml and .trivyignore from the working directory: this one has neither.
cd "$out"

# wanted <build name or image>: the --only filter.
wanted() {
  local o
  ((${#only[@]} == 0)) && return 0
  for o in "${only[@]}"; do [ "$o" = "$1" ] && return 0; done
  return 1
}
# field <yq path>: one value of the list, "" when absent.
field() { "$YQ" "$1 // \"\"" "$CATALOG"; }

failed=()
rows_built=() rows_external=() rows_skipped=()

# counts <trivy json>: "critical|high|medium|low|unknown|with a fix" over every finding of the report.
counts() {
  jq -r '[.Results[]?.Vulnerabilities[]?] as $v
    | [("CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN") as $s | [$v[] | select(.Severity == $s)] | length]
      + [[$v[] | select((.FixedVersion // "") != "")] | length]
    | map(tostring) | join(" | ")' "$1"
}

# scan <report name> <image>: the three reports, and the summary row in $row; returns 1 when trivy fails.
scan() {
  local name=$1 image=$2 json="$out/images/$1.json" digest
  say "scanning $image"
  if ! "$TRIVY" image --cache-dir "$CACHE" --skip-db-update --image-src docker --scanners vuln \
    --timeout 60m --quiet --format json --output "$json" "$image"; then
    failed+=("$name: trivy could not scan $image")
    return 1
  fi
  "$TRIVY" convert --quiet --format table --output "$out/images/$name.txt" "$json"
  "$TRIVY" convert --quiet --format cyclonedx --output "$out/images/$name.cdx.json" "$json"
  digest=$(jq -r '(.Metadata.RepoDigests // [])[0] // .Metadata.ImageID' "$json")
  row="| $name | \`$image\` | \`$digest\` | $(counts "$json") |"
}

# One database for every report of the run.
say "updating the vulnerability database"
"$TRIVY" image --cache-dir "$CACHE" --download-db-only --quiet
scanner=$("$TRIVY" version --cache-dir "$CACHE" --format json)

# --- The repository's own dependency files and the Dependabot alerts ---------------------------------------------
source_note="Not scanned (--no-source or --only)."
dependabot_note="Not exported (--no-source or --only)."
if [ "$source_scan" = yes ]; then
  mkdir -p "$out/source"
  say "scanning the repository's dependency files"
  # The lint gate's file patterns and skipped directories (.github/linters/trivy.yaml), and the wheelhouse and
  # model caches nothing installs from.
  if "$TRIVY" fs --cache-dir "$CACHE" --skip-db-update --scanners vuln --quiet \
    --file-patterns 'pip:(^|/)requirements[^/]*\.txt$' \
    --skip-dirs .tools --skip-dirs '**/.venv' --skip-dirs '**/node_modules' --skip-dirs enterprise-agent-toolkit \
    --skip-dirs '**/.wheels' --skip-dirs '**/.models' \
    --format json --output "$out/source/repository.json" "$ROOT"; then
    "$TRIVY" convert --quiet --format table --output "$out/source/repository.txt" "$out/source/repository.json"
    "$TRIVY" convert --quiet --format cyclonedx --output "$out/source/repository.cdx.json" \
      "$out/source/repository.json"
    source_note="| Critical | High | Medium | Low | Unknown | With a fix |
|---|---|---|---|---|---|
| $(counts "$out/source/repository.json") |

Reports: \`source/repository.txt\`, \`source/repository.json\`, \`source/repository.cdx.json\`."
  else
    failed+=("repository: trivy fs failed")
    source_note="Failed: see the run's output."
  fi

  remote=$(git -C "$ROOT" remote get-url origin 2>/dev/null || true)
  repo=$(sed -nE 's#^(https://|git@)github\.com[:/]([^/]+/[^/]+)$#\2#p' <<<"${remote%.git}")
  if [ -z "$repo" ]; then
    dependabot_note="Not exported: origin is not a GitHub repository."
  elif ! command -v gh >/dev/null; then
    dependabot_note="Not exported: the gh CLI is not installed."
  elif gh api --paginate "repos/$repo/dependabot/alerts?state=open&per_page=100" 2>"$out/logs/dependabot.log" |
    jq -s 'add // []' >"$out/source/dependabot-alerts.json"; then
    rm -f "$out/logs/dependabot.log"
    jq -r '"| Severity | Package | Ecosystem | Manifest | Advisory | CVE | Fixed in |",
      "|---|---|---|---|---|---|---|",
      (sort_by(.security_advisory.severity as $s | ["critical", "high", "medium", "low"] | index($s))[]
        | "| \(.security_advisory.severity) | \(.dependency.package.name) | \(.dependency.package.ecosystem)"
          + " | \(.dependency.manifest_path) | \(.security_advisory.ghsa_id) | \(.security_advisory.cve_id // "")"
          + " | \(.security_vulnerability.first_patched_version.identifier // "") |")' \
      "$out/source/dependabot-alerts.json" >"$out/source/dependabot-alerts.md"
    dependabot_note="$(jq -r 'length' "$out/source/dependabot-alerts.json") open alerts on $repo's default branch \
(not necessarily this commit): $(jq -r 'group_by(.security_advisory.severity)
      | map("\(length) \(.[0].security_advisory.severity)") | join(", ") | if . == "" then "none" else . end' \
      "$out/source/dependabot-alerts.json").

Reports: \`source/dependabot-alerts.md\`, \`source/dependabot-alerts.json\`."
  else
    rm -f "$out/source/dependabot-alerts.json"
    dependabot_note="Not exported: gh could not read the alerts (logs/dependabot.log)."
  fi
fi

# --- Images built from this repository ----------------------------------------------------------------------------
proxy_args=()
for v in http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY; do
  [ -z "${!v:-}" ] || proxy_args+=(--build-arg "$v")
done
bdba_saved=()
matched=0
for ((i = 0; i < $("$YQ" '.build | length' "$CATALOG"); i++)); do
  name=$(field ".build[$i].name")
  wanted "$name" || continue
  matched=$((matched + 1))
  tag="imf-sca/$name:$tag_suffix"
  if [ "$build" = yes ]; then
    dockerfile=$(field ".build[$i].dockerfile")
    context=$(field ".build[$i].context")
    context=${context:-$(dirname "$dockerfile")}
    prepare=$(field ".build[$i].prepare")
    network=$(field ".build[$i].network")
    args=(build --progress plain --file "$ROOT/$dockerfile" --tag "$tag" "${proxy_args[@]}")
    [ "$pull" = no ] || args+=(--pull)
    [ -z "$network" ] || args+=(--network "$network")
    while IFS= read -r arg; do
      [ -z "$arg" ] || args+=(--build-arg "$arg")
    done < <("$YQ" ".build[$i].build_args // {} | to_entries | .[] | .key + \"=\" + .value" "$CATALOG")
    say "building $tag (log: logs/$name-build.log)"
    log="$out/logs/$name-build.log"
    if [ -n "$prepare" ] && ! (cd "$ROOT" && bash -c "$prepare") >"$log" 2>&1; then
      failed+=("$name: \`$prepare\` failed (logs/$name-build.log)")
      continue
    fi
    if ! docker "${args[@]}" "$ROOT/$context" >>"$log" 2>&1; then
      failed+=("$name: the build failed (logs/$name-build.log)")
      continue
    fi
  elif ! docker image inspect "$tag" >/dev/null 2>&1; then
    failed+=("$name: $tag is not built (run without --no-build)")
    continue
  fi
  scan "$name" "$tag" || continue
  rows_built+=("$row")
  if [ "$bdba" = yes ] && [ "$(field ".build[$i].bdba")" = true ]; then
    mkdir -p "$out/bdba"
    say "saving $tag for BDBA"
    if docker save --output "$out/bdba/$name.tar" "$tag"; then
      bdba_saved+=("bdba/$name.tar")
    else
      failed+=("$name: docker save failed")
    fi
  fi
done

# --- External images ----------------------------------------------------------------------------------------------
# scan_list <pull or skip>: pulls and scans each image of the list; the skip list only with --include-skipped.
scan_list() {
  local list=$1 image report i
  for ((i = 0; i < $("$YQ" ".${list} | length" "$CATALOG"); i++)); do
    image=$(field ".${list}[$i].image")
    wanted "$image" || continue
    matched=$((matched + 1))
    if [ "$list" = skip ] && [ "$include_skipped" = no ]; then
      rows_skipped+=("| \`$image\` | $(field ".skip[$i].reason") |")
      continue
    fi
    report=$(tr '/:@' '___' <<<"$image")
    if [ "$pull" = yes ]; then
      say "pulling $image"
      if ! docker pull --quiet "$image" >/dev/null; then
        failed+=("$image: the pull failed")
        continue
      fi
    elif ! docker image inspect "$image" >/dev/null 2>&1; then
      failed+=("$image: not pulled (run without --no-pull)")
      continue
    fi
    scan "$report" "$image" || continue
    if [ "$list" = skip ]; then
      rows_skipped+=("| \`$image\` | Scanned anyway (--include-skipped): images/$report.txt. $(field ".skip[$i].reason") |")
    else
      rows_external+=("$row")
    fi
  done
}
scan_list pull
scan_list skip
((${#only[@]} == 0 || matched > 0)) || die "--only matched no build name or image in ${CATALOG#"$ROOT"/}"

# --- summary.md and the zip ---------------------------------------------------------------------------------------
header="| Report | Image | Digest | Critical | High | Medium | Low | Unknown | With a fix |
|---|---|---|---|---|---|---|---|---|"
table() {
  if (($# == 0)); then echo "None in this run."; else echo "$header"; printf '%s\n' "$@"; fi
}
{
  echo "# SDL441 Software Composition Analysis: container images"
  echo
  echo "- Date: $(date -u '+%F %H:%M UTC')"
  echo "- Commit: \`$commit\` ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD))"
  [ -z "$dirty" ] || echo "- **The checkout had uncommitted changes:** these images are not exactly the commit's."
  echo "- Scanner: Trivy $(jq -r .Version <<<"$scanner"), vulnerability database updated" \
    "$(jq -r '.VulnerabilityDB.UpdatedAt // "unknown"' <<<"$scanner")"
  echo "- Settings: every severity, unfixed findings included, no ignore file. Counts are findings per report."
  echo "- Image list: \`.github/scripts/scan-images.yaml\`"
  echo
  echo "## Images built from this repository"
  echo
  echo "Built from the commit above; each scan covers the image's base image too."
  echo
  table "${rows_built[@]}"
  echo
  echo "## External images"
  echo
  table "${rows_external[@]}"
  echo
  echo "## Not scanned"
  echo
  if ((${#rows_skipped[@]} == 0)); then echo "None."; else
    echo "| Image | Reason |"
    echo "|---|---|"
    printf '%s\n' "${rows_skipped[@]}"
  fi
  echo
  echo "## Repository dependency files (trivy fs)"
  echo
  echo "$source_note"
  echo
  echo "## Dependabot alerts"
  echo
  echo "$dependabot_note"
  if ((${#bdba_saved[@]})); then
    echo
    echo "## For BDBA"
    echo
    echo "Saved beside this report, not in the zip: ${bdba_saved[*]}"
  fi
  if ((${#failed[@]})); then
    echo
    echo "## Failed"
    echo
    printf -- '- %s\n' "${failed[@]}"
  fi
} >"$out/summary.md"

parts=(summary.md images logs)
[ ! -d source ] || parts+=(source)
rm -f "$out.zip"
python3 -I -m zipfile -c "$out.zip" "${parts[@]}"
say "reports: $out (zipped: $out.zip)"
if ((${#failed[@]})); then
  say "FAILED: ${#failed[@]}:"
  for f in "${failed[@]}"; do say "  $f"; done
  exit 1
fi
