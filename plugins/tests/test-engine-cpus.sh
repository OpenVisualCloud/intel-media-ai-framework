#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Tests for engine-cpus.sh: the per-engine CPU sets derived from a recorded or a synthetic CPU topology.
#
# The recorded host: 2 sockets, 2 NUMA nodes, 128 cores, 256 threads (`lscpu -p=CPU,CORE,SOCKET,NODE`). Each case runs under every awk found (gawk, mawk,
# busybox), as the installer runs whichever the host has. Needs only bash and an awk; no Docker, no network.
#
# Usage: test-engine-cpus.sh
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
derive="$here/../engine-cpus.sh"
recorded="$here/fixtures/lscpu-2-nodes-256-threads.txt"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
failures=0
cases=0

# lscpu -p=CPU,CORE,SOCKET,NODE of a synthetic host: <nodes> <cores per node> <threads per core>, numbered as
# Linux does on Xeon (all first threads, node by node, then all second threads).
synthetic() {
  local nodes=$1 cores=$2 threads=$3 t n c
  echo "# CPU,Core,Socket,Node"
  for ((t = 0; t < threads; t++)); do
    for ((n = 0; n < nodes; n++)); do
      for ((c = 0; c < cores; c++)); do
        echo "$((t * nodes * cores + n * cores + c)),$((n * cores + c)),$n,$n"
      done
    done
  done
}

# Every awk on the host, each in its own directory to put first on PATH.
awks=()
for tool in gawk mawk "busybox awk"; do
  read -ra cmd <<<"$tool"
  command -v "${cmd[0]}" >/dev/null || continue
  [[ ${cmd[0]} != busybox ]] || busybox awk 'BEGIN {}' 2>/dev/null || continue
  dir="$scratch/${cmd[0]}"
  mkdir -p "$dir"
  printf '#!/bin/sh\nexec %s "$@"\n' "$tool" >"$dir/awk"
  chmod +x "$dir/awk"
  awks+=("$dir")
done
((${#awks[@]})) || { echo "FAILED   no awk found"; exit 1; }

# [flag=--inherited] expect <name> <topology file> <allowed CPUs argument> <expected output>
expect() {
  local name="$1" topology="$2" allowed="$3" expected="$4" dir output
  for dir in "${awks[@]}"; do
    cases=$((cases + 1))
    output=$(PATH="$dir:$PATH" bash "$derive" ${flag:+"$flag"} "$allowed" <"$topology" 2>&1) || output="exit $?: $output"
    if [[ $output == "$expected" ]]; then
      echo "ok       $name ($(basename "$dir"))"
    else
      failures=$((failures + 1))
      echo "FAILED   $name ($(basename "$dir"))"
      diff <(printf '%s\n' "$expected") <(printf '%s\n' "$output") | sed 's/^/         /' || true
    fi
  done
}

# Two nodes: the LLM on the physical cores of one, the VLM on those of the other, the rest on the LLM's second threads.
expect "recorded host, default node" "$recorded" "" "LLM 64-127
VLM 0-63
ASR 192-223
EMB 224-239
RR 240-255"
expect "recorded host, binding turned off" "$recorded" auto "auto requested"

# Only the CPUs IMF may use (IMF_CPUS, or the installer's own allowed CPUs).
expect "recorded host, all CPUs allowed: the same sets" "$recorded" 0-255 "LLM 64-127
VLM 0-63
ASR 192-223
EMB 224-239
RR 240-255"
expect "recorded host, 48 cores of node 0 allowed: the VLM gets them" "$recorded" 0-47,64-127,192-255 "LLM 64-127
VLM 0-47
ASR 192-223
EMB 224-239
RR 240-255"
expect "recorded host, 16 cores of node 0 allowed: fewer than its 48 second threads, one-node split plus them" "$recorded" 0-15,64-127,192-255 "LLM 64-127
VLM 0-15,192-239
ASR 240-247
EMB 248-251
RR 252-255"
expect "recorded host, node 0 allowed: node 0 is used" "$recorded" 0-63,128-191 "LLM 0-63
VLM 128-175
ASR 176-183
EMB 184-187
RR 188-191"
expect "recorded host, half of node 1 allowed" "$recorded" 64-95,192-223 "LLM 64-95
VLM 192-215
ASR 216-219
EMB 220-221
RR 222-223"
expect "recorded host, 8 CPUs allowed: too small to split, all roles share them" "$recorded" 0-7 "share NUMA node 0 has 0 SMT siblings in the allowed CPUs, fewer than 16
LLM 0-7
VLM 0-7
ASR 0-7
EMB 0-7
RR 0-7"
expect "recorded host, 8 cores on each node: all roles share all of them" "$recorded" 0-7,64-71 "share NUMA node 1 has 0 SMT siblings in the allowed CPUs, fewer than 16
LLM 0-7,64-71
VLM 0-7,64-71
ASR 0-7,64-71
EMB 0-7,64-71
RR 0-7,64-71"
expect "recorded host, node 0 without its second threads: shared, with the reason" "$recorded" 0-63 "share NUMA node 0 has 0 SMT siblings in the allowed CPUs, fewer than 16
LLM 0-63
VLM 0-63
ASR 0-63
EMB 0-63
RR 0-63"
expect "recorded host, node 0 and one CPU of node 1: the LLM on node 0, the stray CPU to the VLM" "$recorded" 0-63,128-191,64 "LLM 0-63
VLM 64,128-175
ASR 176-183
EMB 184-187
RR 188-191"
expect "recorded host, node 0 and half of node 1: the LLM on the node with more cores, the VLM also on node 1's cores" "$recorded" 0-95,128-223 "LLM 0-63
VLM 64-95,128-175
ASR 176-183
EMB 184-187
RR 188-191"
expect "recorded host, allowed CPUs that do not exist" "$recorded" 300-310 "invalid allowed CPU 300 does not exist; the online CPUs are 0-255"
expect "recorded host, allowed CPUs partly beyond the host" "$recorded" 0-300 "invalid allowed CPU 256 does not exist; the online CPUs are 0-255"
expect "recorded host, a huge range is refused at once" "$recorded" 0-99999999999 "invalid allowed CPU 256 does not exist; the online CPUs are 0-255"
expect "recorded host, allowed CPUs not a cpulist" "$recorded" "0-7;9" "invalid allowed CPUs '0-7;9' are not a cpulist"
expect "recorded host, a space in the cpulist" "$recorded" "0-63, 128-191" "invalid allowed CPUs '0-63, 128-191' are not a cpulist"
expect "recorded host, a range that runs backwards" "$recorded" 63-0 "invalid allowed CPUs '63-0' are not a cpulist"
expect "recorded host, sed's delimiter in the cpulist" "$recorded" "0-7|9" "invalid allowed CPUs '0-7|9' are not a cpulist"
# The CPUs the installer may run on (its own affinity, --inherited) may name CPUs that are not online: skipped.
flag=--inherited expect "recorded host, inherited affinity with offline CPUs: the online ones" "$recorded" 0-511 "LLM 64-127
VLM 0-63
ASR 192-223
EMB 224-239
RR 240-255"
flag=--inherited expect "recorded host, inherited affinity: node 0" "$recorded" 0-63,128-191 "LLM 0-63
VLM 128-175
ASR 176-183
EMB 184-187
RR 188-191"

synthetic 1 8 2 >"$scratch/1x16"
expect "1 node, 16 threads: too small" "$scratch/1x16" "" "auto NUMA node 0 has 8 SMT siblings, fewer than 16"
synthetic 2 4 2 >"$scratch/2x8"
expect "2 nodes of 8 threads: too small" "$scratch/2x8" "" "auto NUMA node 1 has 4 SMT siblings, fewer than 16"
synthetic 1 32 1 >"$scratch/no-smt"
expect "1 node, 32 cores without SMT" "$scratch/no-smt" "" "auto NUMA node 0 has 0 SMT siblings, fewer than 16"
synthetic 2 32 1 >"$scratch/2x32-no-smt"
expect "2 nodes of 32 cores without SMT, 16 of each allowed: all roles share all of them" "$scratch/2x32-no-smt" 0-15,32-47 "share NUMA node 1 has 0 SMT siblings in the allowed CPUs, fewer than 16
LLM 0-15,32-47
VLM 0-15,32-47
ASR 0-15,32-47
EMB 0-15,32-47
RR 0-15,32-47"
synthetic 1 16 2 >"$scratch/1x32"
expect "1 node, 16 cores, 32 threads: smallest split" "$scratch/1x32" "" "LLM 0-15
VLM 16-27
ASR 28-29
EMB 30
RR 31"
synthetic 2 24 2 >"$scratch/2x48"
expect "2 nodes of 24 cores, 48 threads" "$scratch/2x48" "" "LLM 24-47
VLM 0-23
ASR 72-83
EMB 84-89
RR 90-95"

# Sub-NUMA clustering: <sockets> <nodes per socket> <cores per node>, two threads per core. The LLM keeps one node
# (vLLM places its memory on one node); ASR, the embedder and the reranker take the physical cores of a second node so
# they do not share the LLM node's memory; the VLM gets the physical cores of every remaining node, so none sits idle.
snc() {
  local per=$2 cores=$3 nodes=$(($1 * $2)) t n c
  echo "# CPU,Core,Socket,Node"
  for ((t = 0; t < 2; t++)); do
    for ((n = 0; n < nodes; n++)); do
      for ((c = 0; c < cores; c++)); do
        echo "$((t * nodes * cores + n * cores + c)),$((n * cores + c)),$((n / per)),$n"
      done
    done
  done
}
snc 2 3 21 >"$scratch/snc3"
expect "2 sockets, SNC3: LLM on node 5, ASR/EMB/RR on node 4, VLM on nodes 0-3" "$scratch/snc3" "" "LLM 105-125
VLM 0-83
ASR 84-93
EMB 94-98
RR 99-104"
snc 2 2 32 >"$scratch/snc2"
expect "2 sockets, SNC2: LLM on node 3, ASR/EMB/RR on node 2, VLM on nodes 0-1" "$scratch/snc2" "" "LLM 96-127
VLM 0-63
ASR 64-79
EMB 80-87
RR 88-95"
snc 2 2 16 >"$scratch/snc2-16"
expect "2 sockets, SNC2 16 cores/node (128 threads): LLM on node 3, ASR/EMB/RR on node 2, VLM on nodes 0-1" "$scratch/snc2-16" "" "LLM 48-63
VLM 0-31
ASR 32-39
EMB 40-43
RR 44-47"
snc 1 3 28 >"$scratch/snc3-1s"
expect "1 socket, SNC3: LLM on node 2, ASR/EMB/RR on node 1, VLM on node 0" "$scratch/snc3-1s" "" "LLM 56-83
VLM 0-27
ASR 28-41
EMB 42-48
RR 49-55"
# 3+ nodes where dropping one node leaves the remaining nodes too small for the VLM share: falls back to all other
# nodes for VLM and SMT siblings of the LLM node for ASR/EMB/RR (proves cores_of does not leak taken[] across calls).
expect "2 sockets, SNC2 with small node 0-1 slice: falls back to 2-node split" "$scratch/snc2-16" "0-7,32-47,48-63,112-127" "LLM 48-63
VLM 0-7,32-47
ASR 112-119
EMB 120-123
RR 124-127"

# Core ids repeat per socket and NUMA information is missing (one node): sockets keep the cores apart.
{
  echo "# CPU,Core,Socket,Node"
  for t in 0 1; do for s in 0 1; do for c in $(seq 0 7); do echo "$((t * 16 + s * 8 + c)),$c,$s,"; done; done; done
} >"$scratch/no-numa"
expect "no NUMA information, core ids per socket" "$scratch/no-numa" "" "LLM 0-15
VLM 16-27
ASR 28-29
EMB 30
RR 31"
# Nodes listed high to low (node 1 = CPUs 0-31, node 0 = CPUs 32-63), the two threads of a core adjacent: of two
# equal nodes the LLM gets the highest-numbered one, whatever the order.
for i in $(seq 0 63); do n=$((i < 32 ? 1 : 0)); echo "$i,$((i / 2)),$n,$n"; done >"$scratch/descending"
expect "nodes listed high to low, adjacent threads" "$scratch/descending" "" "LLM $(seq -s, 0 2 30)
VLM $(seq -s, 32 2 62)
ASR $(seq -s, 1 2 15)
EMB 17,19,21,23
RR 25,27,29,31"
: >"$scratch/empty"
expect "no lscpu output" "$scratch/empty" "" "auto CPU topology not readable"
printf '# CPU,Core,Socket,Node\n0,,,\n1,,,\n' >"$scratch/no-cores"
expect "no core ids" "$scratch/no-cores" "" "auto CPU topology not readable"

echo "$cases cases, $failures failed"
((failures == 0))
