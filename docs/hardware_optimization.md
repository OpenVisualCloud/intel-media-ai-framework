# Hardware Optimization for the Media AI Framework

## Choosing the CPUs

By default the script uses every CPU of the host and gives each model engine its own share. Read this section when
only part of the host is for the Media AI Framework, or to check where the models run.

### 1. Look at the host

```bash
lscpu | grep -E '^(Socket|Core|Thread|NUMA node)'
```

On a two-socket host with 64 cores per socket, it prints:

```text
Thread(s) per core:  2
Core(s) per socket:  64
Socket(s):           2
NUMA node(s):        2
NUMA node0 CPU(s):   0-63,128-191
NUMA node1 CPU(s):   64-127,192-255
```

Here each NUMA node is one socket with its own memory; some hosts split a socket into several nodes. With two
threads per core, CPU `n` and CPU `n+128` here are the two threads of one core.

### 2. Pick the CPUs

- **Give it the CPUs no other work uses.** If other jobs on the host are pinned to CPUs, leave those out: even
  a few busy threads of another job on the reasoning model's cores slow it down a lot.
- **Give whole cores:** both threads of each core, for example `0-31` together with `128-159`.
- **Prefer a whole NUMA node, or more.** The reasoning model's speed is set by the memory bandwidth of its node,
  and the other models then fit beside it.
- **More cores make curation faster;** the reasoning model needs one node.
- **For the full performance, give it the whole host:** run the script without `IMF_CPUS`. A second socket mainly
  speeds up curation and search; the reasoning model already runs at its full speed on one socket.
- **One socket is the best share of a shared host:** curation takes somewhat longer, and answers are about as fast.
- **Below one socket, everything slows down.** The fewer cores, the slower both answers and curation.
- **16 cores with their second threads is the smallest set the script splits;** below that, or with first threads
  only (such as `0-63` here), every engine shares the whole set, and the script warns.

### 3. Install with them

```bash
IMF_CPUS=0-63,128-191 ./installation.sh      # one socket of the host above
```

- Only `IMF_CPUS` is saved, in `enterprise-agent-toolkit/docker/config.cfg`, so later runs keep it.
  `IMF_CPUS= ./installation.sh` (empty) clears it, and `IMF_CPUS=auto` turns the placement off, leaving vLLM's own.
- Without `IMF_CPUS`, the script splits the CPUs it may run on itself. So starting it under
  `taskset -c 0-63,128-191`, or in a cgroup with a cpuset, places the engines the same way, but for that run only:
  nothing is saved, and a later run from an unrestricted shell spreads the engines over the whole host again.
- An `IMF_CPUS` that is not a list of this host's online CPUs stops the script with the reason, before anything is
  saved. So does any `IMF_CPUS` other than `auto` when `lscpu` is missing, as the script cannot check it.
- A re-run with other CPUs recreates exactly the engines whose CPUs changed.

### 4. Check the placement

The script prints the CPUs of each engine, for example on the whole host above:

```text
✔ engine CPUs: LLM=64-127 VLM=0-63 ASR=192-223 EMB=224-239 RR=240-255
```

- `LLM` is the reasoning model and `VLM` the vision model (Florence-2 by default).
- `ASR` is Whisper, `EMB` the embedder and `RR` the reranker.

### How the CPUs are shared

- **The reasoning model** gets the first thread of each core of one NUMA node: the node with the most cores in the
  set, and of equal ones the highest-numbered.
- **With three or more NUMA nodes (such as sub-NUMA clustering),** when the remaining nodes still have enough cores for
  the vision model's share below, Whisper, the embedder and the reranker take the first threads of a second NUMA node
  (1/2, 1/4 and 1/4) so they do not share the reasoning model's node memory, and the vision model gets the first
  threads of all remaining nodes.
- **With two NUMA nodes (or when another node cannot be spared),** if the other node(s) have at least 3/4 of the
  reasoning model's second threads, the vision model gets the first threads of all of them, and Whisper, the embedder
  and the reranker share the second threads of the reasoning model's cores (1/2, 1/4 and 1/4).
- **Otherwise,** the vision model, Whisper, the embedder and the reranker share the second threads of the reasoning
  model's node: 3/4, 1/8, 1/16 and 1/16. The vision model also gets the first threads of the other nodes' cores
  in the set: with `IMF_CPUS=0-95,128-223` on the host above, `VLM 64-95,128-175`.
- **Per-node memory check:** on multi-node hosts, the installer checks that the engines bound to each NUMA node fit
  there. vLLM binds an engine's memory to the node of its first CPU, also when its CPUs span several nodes (for example
  the vision model with Sub-NUMA Clustering); Florence-2, which is not bound, counts its share on each of its nodes. A
  node's room is its total memory less its reserved huge pages and 6% for the system, not what is free at that moment,
  so a re-run decides the same way. If the engines do not fit, the installer warns and disables strict NUMA memory
  binding (`SYS_NICE`) for them, so Linux may spill allocations to other nodes instead of thrashing swap or failing with
  OOM. vLLM still wants an engine's KV cache free on its first CPU's node: if startup still fails, disable Sub-NUMA
  Clustering in the BIOS or pick smaller models.
- **The CPUs no engine gets are left to the rest of the stack:** the second threads of the other nodes (128-191 on
  the whole host above), and the CPUs outside the set.
- **Two models picked in one category share its CPUs:** both reasoning models, several ASR models, or
  Florence-2 and Qwen3-VL.
- **Florence-2 captions on one worker process per 4 of its CPUs,** at most one per 2 GB of its 32 GB memory limit,
  so at most 15 (`plugins/florence2/pool.py`). The script gives it its CPUs as `FLORENCE_CPUS`.
- **When the set cannot be split,** because the reasoning model's node has fewer than 16 second threads in it (no
  second threads, or too few cores), the script warns, and:
  - with `IMF_CPUS` or `taskset` leaving CPUs out, every engine shares the whole set;
  - on the whole host, the engines keep vLLM's own binding, on every CPU. So they do when `lscpu` is missing and
    `IMF_CPUS` is not set.

The setting places the model engines only, which do nearly all the work. The MCP servers, Langflow, the databases
and the UIs use little CPU and may run on any CPU: rootless Docker ignores CPU limits on containers. The setting
does not limit memory: step 4's table shows what each model needs.
