#!/usr/bin/env bash
# The CPUs each vLLM engine is bound to (VLLM_CPU_OMP_THREADS_BIND), derived from the host's CPU topology.
#
# The reasoning LLM gets the physical cores (the first thread of each core) of one NUMA node: vLLM places an
# engine's memory on one node. When the other nodes have at least the VLM's share below of physical cores, the VLM
# gets the physical cores of all of them (with sub-NUMA clustering a socket has several nodes), and the other
# threads of the LLM's cores (SMT siblings) are split 1/2, 1/4 and 1/4 to Whisper, the embedder and the reranker:
# on two nodes of 64 cores, 64, 64, 32, 16 and 16 CPUs. Otherwise the siblings are split, in CPU order, 3/4 to the VLM, 1/8 to
# Whisper, 1/16 to the embedder and the rest to the reranker: 64, 48, 8, 4 and 4 CPUs on one node of 64 cores.
# installation.sh writes them into the toolkit's model-configs.yaml; vLLM does the binding.
#
# Usage: lscpu -p=CPU,CORE,SOCKET,NODE | engine-cpus.sh [--inherited] [ALLOWED]
#   ALLOWED  the CPUs the engines may use, as a cpulist ("0-63,128-191"); empty: every CPU; "auto": no binding.
#            Only these are split; the LLM's node is the one with the most allowed physical cores (of equal ones,
#            the highest-numbered). Physical cores of other nodes too few for the VLM's share are added to it.
#   --inherited  ALLOWED is the caller's own affinity, which may name CPUs that are not online: those are skipped.
#            Without it, every CPU in ALLOWED must be online.
# Prints one "<ROLE> <cpulist>" line per role (LLM, VLM, ASR, EMB, RR), or a single line:
#   "auto <reason>"     the engines keep vLLM's automatic binding: "auto requested", the topology is unreadable, or
#                       the node has fewer than 16 SMT siblings (no SMT, or a host too small to split);
#   "invalid <reason>"  ALLOWED is not a cpulist, or names a CPU that is not online.
# When ALLOWED leaves out some CPUs and what is left is too small to split, a "share <reason>" line comes first and
# every role gets all of the allowed CPUs: automatic binding would use the others too.
set -euo pipefail

strict=1
if [[ ${1:-} == --inherited ]]; then
  strict=0
  shift
fi
allowed=${1:-}
if [[ $allowed == auto ]]; then
  echo "auto requested"
  exit 0
fi
not_cpulist() {
  echo "invalid allowed CPUs '$allowed' are not a cpulist"
  exit 0
}
if [[ -n $allowed ]]; then
  [[ $allowed =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] || not_cpulist
  IFS=, read -ra ranges <<<"$allowed"
  for r in "${ranges[@]}"; do
    # The two ends without leading zeros, compared as strings of digits: a huge number does not overflow.
    [[ ${r%-*} =~ ^0*([0-9]+)$ ]] && from=${BASH_REMATCH[1]}
    [[ ${r#*-} =~ ^0*([0-9]+)$ ]] && to=${BASH_REMATCH[1]}
    ((${#from} < ${#to})) || [[ ${#from} == "${#to}" && ! $from > $to ]] || not_cpulist
  done
fi

awk -F, -v allowed="$allowed" -v strict="$strict" '
  # Compress sorted CPU ids into a cpulist ("64-127,192-195").
  function cpulist(ids, n,    out, i, start) {
    out = ""
    for (i = 1; i <= n; i++) {
      start = ids[i]
      while (i < n && ids[i + 1] == ids[i] + 1) i++
      out = out (out == "" ? "" : ",") (start == ids[i] ? start : start "-" ids[i])
    }
    return out
  }
  # Insertion sort of a[1..n] (numeric); n is small (a few hundred CPUs).
  function sort_ids(a, n,    i, j, v) {
    for (i = 2; i <= n; i++) {
      v = a[i]
      for (j = i - 1; j >= 1 && a[j] > v; j--) a[j + 1] = a[j]
      a[j + 1] = v
    }
  }
  # Split sorted CPU ids into physical cores (the first thread of each core, in CPU order) and SMT siblings
  # (the later threads); returns the number of physical cores.
  function cores_of(ids, n, phys, sib,    i, np, ns) {
    np = ns = 0
    for (i = 1; i <= n; i++) {
      if (core[ids[i]] in taken) sib[++ns] = ids[i]
      else { taken[core[ids[i]]] = 1; phys[++np] = ids[i] }
    }
    return np
  }
  function slice(src, from, count, dst,    i) {
    for (i = 1; i <= count; i++) dst[i] = src[from + i - 1]
  }
  # Whether CPU c is in the allowed ranges.
  function is_allowed(c,    r) {
    for (r = 1; r <= nr; r++) if (c >= lo[r] && c <= hi[r]) return 1
    return 0
  }
  BEGIN {
    nr = split(allowed, parts, ",")
    for (i = 1; i <= nr; i++) {
      m = split(parts[i], range_, "-")
      lo[i] = range_[1] + 0; hi[i] = range_[m] + 0
    }
  }
  /^#/ || NF == 0 { next }
  $1 !~ /^[0-9]+$/ || $2 !~ /^[0-9]+$/ { bad = 1; next }
  {
    online[$1 + 0] = 1; all[++nall] = $1 + 0
    if ($1 + 0 > last) last = $1 + 0
  }
  allowed != "" && !is_allowed($1 + 0) { left_out = 1; next }
  {
    seen = 1
    numa = ($4 == "") ? 0 : $4 + 0  # no NUMA information: one node
    cpu[numa, ++count[numa]] = $1 + 0
    core[$1 + 0] = $3 "/" $2  # core ids may repeat across sockets
    if (!((numa, core[$1 + 0]) in node_core)) { node_core[numa, core[$1 + 0]] = 1; cores[numa]++ }
    every[++nevery] = $1 + 0
  }
  END {
    if (bad || nall == 0) { print "auto CPU topology not readable"; exit }
    if (strict) {
      # Every allowed CPU must be online; the ranges are checked only up to the last CPU, so a huge one is quick.
      for (r = 1; r <= nr; r++)
        for (x = lo[r]; x <= hi[r]; x++)
          if (x > last || !(x in online)) {
            sort_ids(all, nall)
            print "invalid allowed CPU " x " does not exist; the online CPUs are " cpulist(all, nall)
            exit
          }
    }
    if (!seen) { print "auto none of the allowed CPUs " allowed " exist"; exit }
    # The LLM node: the most allowed physical cores; of equal ones, the highest-numbered.
    n = -1
    for (k in count) if (n < 0 || cores[k] > cores[n] || (cores[k] == cores[n] && k + 0 > n)) n = k + 0
    for (i = 1; i <= count[n]; i++) ids[i] = cpu[n, i]
    sort_ids(ids, count[n])
    np = cores_of(ids, count[n], phys, sib); ns = count[n] - np
    # The other nodes with allowed CPUs: their physical cores serve the VLM. With sub-NUMA clustering a socket has
    # several nodes; the LLM keeps one (vLLM places its memory on one node), and the VLM takes all the others.
    o = -1; on = 0
    for (k in count) if (k + 0 != n) { o = 1; for (i = 1; i <= count[k]; i++) oids[++on] = cpu[k, i] }
    if (o >= 0) {
      sort_ids(oids, on)
      onp = cores_of(oids, on, ophys, osib)
    }
    if (ns < 16 && left_out) {
      print "share NUMA node " n " has " ns " SMT siblings in the allowed CPUs, fewer than 16"
      sort_ids(every, nevery)
      split("LLM VLM ASR EMB RR", roles, " ")
      for (i = 1; i <= 5; i++) print roles[i] " " cpulist(every, nevery)
      exit
    }
    if (ns < 16) { print "auto NUMA node " n " has " ns " SMT siblings, fewer than 16"; exit }
    print "LLM " cpulist(phys, np)
    vlm = ns - int(ns / 8) - 2 * int(ns / 16)  # the VLM share of the second threads, on one node
    if (o >= 0 && onp >= vlm) {
      # Two nodes: the VLM on the physical cores of the other node (their second threads made it slower); the
      # second threads of the LLM node split 1/2, 1/4 and 1/4 to Whisper, the embedder and the reranker.
      asr = int(ns / 2); emb = int(ns / 4); rr = ns - asr - emb
      slice(sib, 1, asr, b); slice(sib, asr + 1, emb, c); slice(sib, asr + emb + 1, rr, d)
      print "VLM " cpulist(ophys, onp)
    } else {
      emb = int(ns / 16); rr = emb; asr = int(ns / 8)
      slice(sib, 1, vlm, a); slice(sib, vlm + 1, asr, b); slice(sib, vlm + asr + 1, emb, c)
      slice(sib, vlm + asr + emb + 1, rr, d)
      # Physical cores of the other nodes, too few for the VLM alone, go to the VLM too rather than to no engine.
      na = vlm
      for (i = 1; i <= onp; i++) a[++na] = ophys[i]
      sort_ids(a, na)
      print "VLM " cpulist(a, na)
    }
    print "ASR " cpulist(b, asr)
    print "EMB " cpulist(c, emb)
    print "RR " cpulist(d, rr)
  }
'
