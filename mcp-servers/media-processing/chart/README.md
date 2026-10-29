# Running the media tools on Kubernetes

This chart runs the media-processing MCP server as a cluster service. One pod, one stable address,
restarted when it dies, callable by name from any other workload in the cluster.

`deploy.sh` beside it does the whole job in one command, including building the image and putting it
somewhere the cluster can actually start it.

## Do you need this?

Probably not, if you are the only caller. `make serve-http` starts the same server on your own machine
in seconds, and [Try It Locally](../docs/using/setup.md) is the shorter road.

Use the chart when something other than you calls these tools. An agent in the cluster, a sibling MCP
server, a scheduled job. The things you get over `docker run` are a DNS name that survives a pod being
replaced, a restart when the process dies, resource limits, and a rollout that does not drop the old pod
until the new one answers.

## Quick start

On a machine with no cluster at all:

```bash
./deploy.sh --install-cluster
```

That installs k3s and helm, waits for the node, builds the image, publishes it into the cluster, installs
the chart, and finishes by making a real `tools/list` call so you know it serves. Expect five to ten
minutes on the first run, most of it the image build.

If you already have a cluster and `kubectl` reaches it:

```bash
./deploy.sh
```

Both are safe to re-run. Nothing is destroyed, and an existing cluster is left alone.

When it finishes you get two addresses:

```
In-cluster : http://media-processing-mcp.media-ai-framework.svc.cluster.local:8765/mcp
NodePort   : http://<node-ip>:30822/mcp
```

`./deploy.sh --help` lists every option. Everything is optional and has a working default, apart from the
hosted-model settings, which are deliberately empty.

## What it deploys

Three Kubernetes objects. A Deployment holding one replica of the pinned image, a NodePort Service
publishing container port 8765 as 30822 on the node, and a ServiceAccount with no permissions and no API
token mounted, because nothing in the pod talks to Kubernetes.

Two volumes, and both are worth understanding before you change anything.

The workspace is a `hostPath`, not a PersistentVolumeClaim. Your videos live in a real directory on the
node, and the pod reads that same directory. You add a video with `cp`. You read a published frame with
`ls`. No `kubectl cp`, no exec permission, no sidecar. The cost is that this deployment only works on one
node, which is covered under [Limits](#limits).

Staging is a separate `emptyDir` with a size limit, mounted at `/staging`. The server copies each verified
source there before it decodes anything. Without that volume the copies land in the pod's own writable
layer, where nothing accounts for them, and a few concurrent 2 GB sources push the node into disk
pressure. The kubelet then evicts pods, which looks nothing like the real cause.

The chart sets `command` explicitly because the pinned DL Streamer base image has an entry point of its
own that does not start this server.

## What the deploy does, and why each step is there

1. Checks its tools, that `kubectl` reaches a cluster, and that it can list nodes. Every one of these
   otherwise surfaces later as something misleading, like a Helm timeout.
2. Creates `inputs/` and `.model-cache/` on the node and gives them to uid 1000, the image's own user. It
   refuses a path like `/` or your home directory, and it only takes ownership of directories it created.
3. Builds the image offline from a wheelhouse it downloads first. `SKIP_BUILD=true` reuses the image
   already in your builder.
4. Publishes the image into the cluster's containerd. See below.
5. Works out whether a hosted model endpoint is available, and says which way it went.
6. Installs the chart with `helm upgrade --install --wait`.
7. Calls `tools/list` against the published port and prints the tools that came back.

Step 7 is the one I would keep if I had to drop the rest. Readiness here is a TCP connect, so a process
that opens the socket and then fails to serve still reads as ready, and Helm still reports success. Only a
real call can tell the difference. If that call does not answer after three tries, the script prints a red
banner and exits non-zero rather than claiming a working deployment.

### Getting the image into the cluster is the part that bites

Nothing pushes to a registry, so the image you just built has to end up in the containerd that the kubelet
reads. That is not the containerd your builder writes to. Docker and podman keep images in their own
stores. A k3s node runs a second containerd of its own, so even `ctr -n k8s.io images import` against the
system socket publishes into a place the cluster never looks.

`deploy.sh` reads the runtime off the node, imports into the right one, tags the image
`localhost/<name>:<tag>` because containerd matches references exactly, and then confirms that exact
reference through `crictl`, which is the kubelet's own view. Get this wrong and the pod sits in
`ImagePullBackOff`, because `localhost/…` is not a registry anything can fall back to.

By hand:

```bash
docker tag media-processing-mcp:1.0.0 localhost/media-processing-mcp:1.0.0
docker save localhost/media-processing-mcp:1.0.0 -o /tmp/mp-mcp.tar
sudo k3s ctr images import /tmp/mp-mcp.tar        # kubeadm node: sudo ctr -n k8s.io images import
sudo k3s crictl images | grep media-processing    # the check that matters
SKIP_BUILD=true SKIP_PUBLISH=true ./deploy.sh
```

`SKIP_PUBLISH=true` matters there. `SKIP_BUILD` only skips the build, so without it the script exports and
imports the image all over again. It is also the way in for a cluster whose runtime `deploy.sh` does not
recognise. Publish the image however that cluster expects, then skip the step. A cluster that needs a
registry instead means setting `image.repository` and `image.pullSecrets` in `values.yaml`, which
`deploy.sh` does not do for you.

## Adding a video

The workspace is a directory on the node, so a source arrives by copying it there. One command, because
the pod runs as uid 1000 and cannot read a root-owned file:

```bash
sudo install -o 1000 -g 1000 -m 0644 myvideo.mp4 \
  /tmp/media-ai-framework-media-processing-workspace/inputs/
```

Call `list_workspace_inputs` first. It returns each source with the `expected_sha256` that every other
media call requires, and a digest you worked out yourself is refused.
[Your First Tool Call](../docs/using/first-tool-call.md) shows one exchange in full.

Artifacts appear under `artifacts/` in the same directory as the pod writes them, readable without root.

## Which addresses work

Both of these reach the server:

- `http://<node-ip>:30822/mcp` from outside the cluster.
- `http://media-processing-mcp.<namespace>.svc.cluster.local:8765/mcp` from another pod, along with the
  shorter names Kubernetes DNS resolves. In the same namespace, `media-processing-mcp:8765` is the one you
  will actually type.

DNS is not what decides this. The server matches the `Host` header exactly and answers `421` to anything
it was not told about, so `deploy.sh` lists all four Service forms, the node's address and hostname on the
published port, and loopback on both ports. A caller arriving on something else, a ClusterIP or an Ingress
hostname, has to be added to `MEDIA_MCP_HTTP_ALLOWED_HOSTS`. The startup log prints every name the server
answers, which is the fastest way to check.
[Transport](../docs/using/transport.md#streamable-http) owns the rule itself.

Behind a corporate proxy, tell your client to bypass it for the node's address. Otherwise the proxy
intercepts a request to your own machine and the failure looks like a broken server.

## Which tools you get

A tool appears only when the deployment configured what it needs. A missing tool is absent from
`tools/list` rather than present and failing, which is the honest answer to a dependency nobody supplied.
[Try It Locally](../docs/using/setup.md#what-you-configure-decides-which-tools-exist) owns the full rule.

| Tools | How this deployment gets them |
|---|---|
| `list_workspace_inputs`, `probe_video`, `probe_audio`, `extract_audio`, `sample_frames`, `clip_video`, `chunk_video` | the workspace alone, so always |
| `detect_objects` | a model cache holding a committed profile's verified bytes |
| `caption_image` | `INFERENCE_BASE_URL` and `INFERENCE_VISION_MODEL` together |
| `transcribe_audio` | those two, plus `INFERENCE_TRANSCRIBE_MODEL` |
| `detect_video_events` | not available from this chart. It needs an analysis profile package's own entry point, and this chart runs `python -m media_mcp`, which installs none |

### Hosted models

`deploy.sh` finds an endpoint two ways. `INFERENCE_BASE_URL` if you pass one, otherwise the
`genai-gateway-service` in `GATEWAY_NAMESPACE` if that Service exists. It reads the API key from that
gateway's own `LITELLM_MASTER_KEY` unless you pass `INFERENCE_API_KEY`.

`INFERENCE_VISION_MODEL` has no default and the script never guesses it. Nothing offline can check a model
name, and a name the endpoint does not serve registers the tool and then fails every call, which reads to
a caller like their request being wrong instead of a name somebody should fix. Check it against the
endpoint first, using the procedure in
[Try It Locally](../docs/using/setup.md#what-you-configure-decides-which-tools-exist), then:

```bash
INFERENCE_VISION_MODEL=<the id that endpoint registers> ./deploy.sh
```

The server wants the URL and the vision model together and refuses to start with one alone, so the script
sets both or neither. Pass only one and it warns, and both hosted tools stay absent.

### detect_objects

Model bytes live in a checksum-verified cache and never in the image. The cache is part of the workspace,
so you fill it on the node. Do this before the first deploy and you avoid a permissions problem, since
`deploy.sh` hands that directory to uid 1000 afterwards. It needs the project virtualenv from the
[repository README](../README.md) and it needs network:

```bash
make prepare-models MODEL_CACHE=/tmp/media-ai-framework-media-processing-workspace/.model-cache
./deploy.sh
```

Provisioning it after a deploy works too, with `sudo` in front.

Fill it completely or leave it empty. An empty cache is a working deployment with one tool fewer. A
half-filled one stops the server at startup, which in a cluster means `CrashLoopBackOff` with the profile
named in the pod log. [Model Profiles and Acquisition](../docs/using/model-profiles.md) explains why
verification is strict, and what to do when preparation proposes instead of installing.

I have not run this path against a cluster. Everything else on this page was exercised end to end, so
treat the two commands above as the documented procedure rather than a reported result.

## Configuration

Set these in the environment when you run `deploy.sh`.

| Variable | Default | What it does |
|---|---|---|
| `NAMESPACE` | `media-ai-framework` | where the release goes |
| `IMAGE` | `media-processing-mcp:1.0.0` | the local build's name and tag |
| `SKIP_BUILD` | off | reuse the image already in your builder |
| `SKIP_PUBLISH` | off | do not import into the cluster, assume the image is there |
| `SKIP_VERIFY` | off | skip the closing `tools/list` call |
| `CONTAINER_TOOL` | auto | force `podman`, `nerdctl`, or `docker` |
| `NODE_PORT` | `30822` | the published port |
| `NODE_IP` | auto | the address clients dial, which also goes into the allowed-host list |
| `WORKSPACE_HOST_PATH` | `/tmp/media-ai-framework-media-processing-workspace` | the host directory behind the workspace |
| `GATEWAY_NAMESPACE` | `genai-gateway` | where to look for an OpenAI-compatible endpoint |
| `INFERENCE_BASE_URL`, `INFERENCE_VISION_MODEL`, `INFERENCE_TRANSCRIBE_MODEL`, `INFERENCE_API_KEY` | empty | the hosted endpoint |

`IMAGE` splits on the last colon, so a value carrying a registry port or a digest parses in a way you will
not expect. Keep it to `name:tag`.

The `MEDIA_MCP_*` variables these turn into are documented in
[Try It Locally](../docs/using/setup.md#configuration). `values.yaml` is commented throughout if you would
rather set them directly.

## Updating and removing

Re-run `./deploy.sh`. Because the tag does not move and `imagePullPolicy` is `IfNotPresent`, a rebuilt
image under the same tag would otherwise go unnoticed, so the script stamps a `deployedAt` pod annotation
on every run to force the rollout. That annotation is not in `values.yaml`, so a plain `helm upgrade` after
a rebuild gives you no new pod.

```bash
kubectl get pods -n media-ai-framework
kubectl logs -f -n media-ai-framework deploy/media-processing-mcp
helm uninstall media-processing-mcp -n media-ai-framework   # keeps the workspace directory
```

An install made under the earlier defaults lives in the `video-curation` namespace, with its workspace in
`/tmp/video-curation-media-processing-workspace`. Pass both to update it in place rather than install a
second copy beside it:

```bash
NAMESPACE=video-curation WORKSPACE_HOST_PATH=/tmp/video-curation-media-processing-workspace ./deploy.sh
```

Running with the new defaults while that install is still there fails: NodePort 30822 is reserved across
the whole cluster, so creating the new Service is refused, and you are left with a `media-ai-framework`
namespace holding a failed release. Clean that up, then use the command above:

```bash
helm uninstall media-processing-mcp -n media-ai-framework
kubectl delete namespace media-ai-framework
```

The workspace outlives the release. Delete it when you mean to. `/usr/local/bin/k3s-uninstall.sh` removes
a cluster that `--install-cluster` built.

Interrupting a `helm upgrade --wait` can leave the release in `pending-upgrade`, after which every later
run reports that another operation is in progress. `helm rollback media-processing-mcp -n media-ai-framework`
clears it.

## Limits

Five, and I would rather state them than have you find them.

Single node. The `hostPath` workspace ties the pod to whichever node holds those files, and a second
replica would see a different `/workspace`. Leave `replicaCount` at 1. On a multi-node cluster, pin the
pod with `nodeSelector` or move the workspace onto shared storage. `deploy.sh` warns when it counts more
than one node.

No authentication. None, and a NodePort is reachable from anything that can route to the node. The
allowed-host list is not access control, it only rejects unexpected `Host` headers. Keep this off
untrusted networks.

Not durable by default. The workspace sits under `/tmp` and will not survive a reboot. Pass
`WORKSPACE_HOST_PATH` for anything you care about.

No health endpoint. The server speaks Streamable HTTP and nothing else, so both probes are TCP connects.
They prove something is listening, not that it started correctly, which is why the deploy makes a real call
at the end.

Looser than the local container contract. The pinned runtime asks for
a read-only root filesystem and tmpfs mounts, which the Makefile's container targets provide and this chart
does not. The root filesystem is writable, and `/staging` is a disk-backed volume with a size limit rather
than a tmpfs. The bound is there, the memory backing is not. Closing that gap is open work.

A bare `helm install` of this chart brings a pod up but leaves it unreachable, because the default
allowed-host list is loopback only and the workspace directory has to exist with the right ownership first.
`deploy.sh` is the supported path.

## When something is wrong

Failures you would also see locally, a bad checksum or a missing tool or `SOURCE_UNAVAILABLE`, are covered
in [Try It Locally](../docs/using/setup.md#when-a-first-call-fails). These only happen in a cluster.

| Symptom | Cause |
|---|---|
| `ImagePullBackOff` | the image is not in the containerd the kubelet reads. Check `crictl images`, then read [the import section](#getting-the-image-into-the-cluster-is-the-part-that-bites) |
| `CrashLoopBackOff`, log names a profile | a half-filled model cache. Complete it or empty it |
| `CrashLoopBackOff`, log names a directory | the workspace or cache path is not a directory the pod can see. Check the `hostPath` and its ownership |
| `Pending` forever | no node satisfies the pod. `kubectl describe pod` gives the reason at the bottom |
| `421` from one address but not another | that address is not in the allowed-host list. The startup log prints every name that works |
| `ARTIFACT_WRITE_FAILED` | the workspace directory is not writable by uid 1000 |
| pod `Evicted`, node under disk pressure | staging or decode scratch outgrew the pod's ephemeral-storage budget. `staging.sizeLimit` and `resources` in `values.yaml` are the two bounds |
| `DEADLINE_EXCEEDED` or `EXTERNAL_UNAVAILABLE` on a hosted-model call | the pod cannot reach the endpoint, usually a proxy intercepting in-cluster traffic. The deployment's `no_proxy` covers `.svc` and `.svc.cluster.local` |
| connection refused on the NodePort while the pod is `Running` | your client is going through a proxy for the node's address |

`kubectl describe pod` and `kubectl logs` answer almost all of these. On startup the server prints its
bound address, every host name it answers, and its workspace identifier.

## Testing the chart

`tests/unit/test_deployment_chart.py` holds the deployment to what the server actually reads. It needs no
cluster, no container, and no helm, and it runs as part of `make check-fast`. It catches a variable no
module reads, a default set of values that cannot start a pod, the listening port disagreeing across the
three places it is written, and a copy of the pinned image digest drifting out of the Dockerfile.

Anything about a running cluster is out of its reach. `kubectl`, containerd, and the `Host` header all need
a real deployment to check.
