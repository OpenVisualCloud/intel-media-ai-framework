# Intel® Media AI Framework Control Plane UI (V0)

The Control Plane is the administration portal of the Intel® Media AI Framework,
an application built on the [Enterprise Agent Toolkit](https://github.com/intel/enterprise-agent-toolkit).
The toolkit deploys the platform services (LiteLLM, Flowise, Langfuse, Grafana, Ray,
PostgreSQL, Redis and others). The control plane does not deploy anything. It **reads
their status and links to them**.

This README is the source of truth for the control plane's current state, behaviour,
configuration, security and decisions.

- [Current status](#current-status)
- [Quick start](#quick-start)
- [Pages](#pages)
- [Configuration](#configuration)
- [How status is read](#how-status-is-read)
- [Status vocabulary](#status-vocabulary)
- [Architecture](#architecture)
- [Container](#container)
- [Security](#security)
- [Enterprise Agent Toolkit reference](#enterprise-agent-toolkit-reference)
- [Decisions](#decisions)
- [Deferred work](#deferred-work)

## Current status

| Area | State |
|---|---|
| Read status and link to services, `docker` profile | Implemented. Validated against a live single-node toolkit Docker deployment (LiteLLM, Flowise, Langfuse, Langflow). MCP server probes validated against the running MCP servers |
| Read status, `kubernetes` profile | Implemented. Validated on a local kind cluster with stand-in workloads carrying the toolkit's labels, through the read-only ServiceAccount. **Not yet validated on a real toolkit Kubernetes deployment** |
| Simulated mode (sample data, no network) | Implemented, kept as a fallback for design work and demos |
| Container (`Dockerfile`, `compose.yaml`) | Implemented and validated for both profiles. Published on `127.0.0.1` only |
| Optional nginx edge | Minimal: plain HTTP reverse proxy, no TLS, no login. See [Not production-ready yet](#not-production-ready-yet) |
| Editing toolkit configuration and restarting it | Not implemented. Design agreed, see [Deferred work](#deferred-work) |
| Login, access control | Not implemented |
| Automated tests | None. Validation so far is manual, with a headless browser |

To do on the first real toolkit Kubernetes deployment:

- check the default label selectors (`kubectl get deploy,sts,ds -A --show-labels`);
- check the Ray states;
- check that the service URLs reached through ingress sub-paths work.

## Quick start

Development (Node.js 22):

```bash
cd ui/control-plane
npm install
cp .env.example .env.local   # set the mode, profile and the URLs you have
npm run dev                  # http://127.0.0.1:5174
```

| Script | Purpose |
|---|---|
| `npm run dev` | Dev server with the serving layer (`/config.json`, `/proxy`, `/k8s`) |
| `npm run build` | Type-check and build static assets into `dist/` |
| `npm run preview` | Serve the build with the same serving layer, on `127.0.0.1:4173` |
| `npm run lint` | oxlint |

The dev and preview servers listen on loopback only, because they hold the gateway key
and cluster credentials and have no login. `npm run dev -- --host` exposes the dev server
deliberately; do that on a trusted network only.

To run as a container, see [Container](#container).

## Pages

| Route | Page | Content |
|---|---|---|
| `/` | Overview | Environment and profile, integration cards, service readiness list |
| `/models-mcp` | Models & MCP | LiteLLM gateway state, read-only model catalogue (capability from LiteLLM's model mode), per-model health, MCP servers registered in LiteLLM with health and tool count |
| `/pipeline-designer` | Pipeline Designer | Flowise (primary), Langflow (optional, external), registry placeholder |
| `/data-services` | Data Services | PostgreSQL/pgvector, Redis, component-owned storage (MCP search index when `IMF_MCP_SEARCH_URL` is set), pgAdmin link |
| `/distributed-execution` | Distributed Execution | Ray cluster, head and workers, KubeRay operator, Ray Dashboard link |
| `/observability` | Observability | Grafana and Langfuse links, Prometheus, Alertmanager, Loki, OTel Collector, MinIO |
| `/configuration` | Configuration | Read-only preview: profile, component states, endpoints, credential references, toolkit config file names |
| `/access-control`, `/publishing` | Placeholders | Coming later |

External tools are never embedded, never logged into automatically, and never get
credentials added to their URL. They open in a new tab from the page that owns their
domain.

Under the Kubernetes profile every integration card is always shown. One without a URL
shows `Not configured`, and its `Open` button is disabled.

### Docker profile: what works now, and what is hidden

The Docker install (first release) deploys fewer components than the Kubernetes one. Under
`IMF_PLATFORM_PROFILE=docker` the control plane **hides** the components that install does
not deploy. Hidden is not removed: their code stays, and the Kubernetes profile shows them.
The list is one set, `HIDDEN_UNDER_DOCKER` in `src/providers/http/componentStatus.ts`;
delete an id there to show that component under Docker again.

| Page | Works now (Docker) | Hidden, intended for later |
|---|---|---|
| Overview | LiteLLM, Langflow, Data Services, PostgreSQL, pgAdmin, models, MCP servers | Flowise, Ray, Grafana, Langfuse, Kubernetes Dashboard, Redis |
| Models & MCP | Everything | — |
| Pipeline Designer | Langflow, registry placeholder | Flowise |
| Data Services | PostgreSQL/pgvector, LiteLLM storage, MCP search index, pgAdmin | Redis (runs, unused by Intel Media AI Framework), Flowise storage |
| Distributed Execution | Placeholder: "available for Kubernetes deployments", with what the page will show | Ray cluster, head and workers, jobs, KubeRay operator |
| Observability | Placeholder: "available for Kubernetes deployments", with what the page will show | Grafana, Langfuse, Prometheus, Alertmanager, Loki, OTel Collector, MinIO |
| Configuration | Profile, LiteLLM, Langflow, PostgreSQL, pgAdmin, MCP, `docker/config.cfg` | Flowise, Ray, Grafana, Langfuse, Kubernetes Dashboard, Redis; the three `core/inventory/` Kubernetes files |
| Access Control, Publishing | Placeholders (unchanged) | — |

## Configuration

### Principles

- **Runtime, not build time.** The server renders `/config.json` from environment
  variables when it starts, and the browser loads it before the app. The same image
  runs anywhere; changing a value needs a server restart, not a rebuild.
- **The browser only sees what is allowlisted.** `config.allowlist.json` lists the
  variables that may appear in `/config.json`: exact keys plus the pattern
  `IMF_K8S_<KEY>_NAMESPACE|SELECTOR`. Only set, non-empty values are published.
  Credentials are never on the list.
- **One URL per service.** The same URL is used for the browser's `Open` link and for
  the server's status probe, so it must be reachable from both. It must be an absolute
  `http://` or `https://` URL and may include a path, e.g.
  `http://host/observability` for Grafana.
- **A blank URL means the service is not deployed.** The service then reports
  `Not configured` and is never probed. There are no enable/disable flags; what is
  deployed is decided by the toolkit, not by the control plane.
- **The platform profile is stated, not detected.** `IMF_PLATFORM_PROFILE` is `docker`
  or `kubernetes` and is required in live mode.
- An invalid value (missing profile, a non-http URL, a bad namespace) shows a
  configuration error screen at start-up instead of a partly working UI.

Where the values come from:

- **Development:** `.env.local` is read by the dev server.
- **Container:** `.env` is passed with `env_file`.

`.env.example` lists every variable, grouped the same way as the tables below. In the
browser, only `src/config/runtimeConfig.ts` reads configuration.

### A. Values that come from the toolkit deployment

These describe the platform, which the toolkit deploys. The control plane only reads
them. Today they are filled in **by hand** from the toolkit's deployment: its ports and
ingress hosts, the LiteLLM key it generated, the cluster's API address and CA. Later,
the **Intel Media AI Framework master setup script**, which is planned and not part of the toolkit, will
write them after bringing the toolkit up. The toolkit itself does not write this file.

| Variable | Server only | Purpose |
|---|---|---|
| `IMF_PLATFORM_PROFILE` | | `docker` or `kubernetes`. Required in live mode |
| `IMF_LITELLM_URL` | | LiteLLM gateway |
| `IMF_FLOWISE_URL` | | Flowise |
| `IMF_LANGFLOW_URL` | | Langflow (not deployed by the toolkit; external) |
| `IMF_RAY_DASHBOARD_URL` | | Ray Dashboard |
| `IMF_GRAFANA_URL` | | Grafana |
| `IMF_LANGFUSE_URL` | | Langfuse |
| `IMF_KUBERNETES_DASHBOARD_URL` | | Kubernetes Dashboard |
| `IMF_PGADMIN_URL` | | pgAdmin (not deployed by the toolkit; Intel Media AI Framework deploys it from `ui/pgadmin/compose.yaml` at `http://localhost:5050`) |
| `IMF_MCP_SEARCH_URL`, `IMF_MCP_MEDIA_URL`, `IMF_MCP_CURATION_URL` | | Video Curation Search, Media Processing and Media Curation MCP servers (not deployed by the toolkit), base URL without `/mcp`, e.g. `http://host:8000`. Direct `/health` probe, used when LiteLLM cannot report the server, and for servers not registered in LiteLLM; they have no UI to open |
| `IMF_LITELLM_API_KEY` | yes | LiteLLM key. Attached by the proxy to the allowlisted LiteLLM reads only. `/health` and `/v1/models` need it; without it they return 401 and the model catalogue shows an explanation |
| `NODE_EXTRA_CA_CERTS` | yes | PEM bundle of private CAs for `https` service URLs (a Node.js setting, read from the process environment: set it in the shell for development; in a container, mount the file and set its in-container path) |
| `KUBECONFIG` | yes | Kubernetes profile. Kubeconfig of the read-only ServiceAccount; its current context is used. Default `~/.kube/config`. See [Kubernetes access](#kubernetes-access) |
| `IMF_K8S_API_URL` | yes | Kubernetes profile, optional. Replaces the kubeconfig's server address. The API server certificate must be valid for this name |
| `IMF_K8S_<KEY>_NAMESPACE`, `IMF_K8S_<KEY>_SELECTOR` | | Kubernetes profile, optional. Only needed if the toolkit's namespaces or labels differ from the defaults. See [Kubernetes lookups](#kubernetes-lookups) |

"Server only" variables never reach `/config.json` or the browser. The others are
published in `/config.json`, which is public.

### B. The control plane's own settings

The defaults are fine; they normally need no change.

| Variable | Default | Purpose |
|---|---|---|
| `IMF_DATA_SOURCE_MODE` | `simulated` | `simulated` (sample data, no network) or `live` |
| `IMF_PRODUCT_NAME` | `Control Plane` | Header label |
| `IMF_ENVIRONMENT_NAME` | | Environment badge, e.g. `Development` |
| `IMF_REQUEST_TIMEOUT_MS` | `20000` | Timeout of each upstream call |
| `IMF_SNAPSHOT_TTL_MS` | `10000` | How long one status reading is reused across a page |
| `IMF_TLS_INSECURE_SKIP_VERIFY` | | `true` disables certificate checks for `https` service URLs and logs a warning. Prefer `NODE_EXTRA_CA_CERTS`. Server only |

### C. Build and container settings

| Variable | Where | Default | Purpose |
|---|---|---|---|
| `VITE_APP_BASE_PATH` | build time (build arg in compose) | `/` | Serve the UI under a sub-path, e.g. `/media-ai/`. The only build-time setting |
| `IMF_CP_PORT` | compose | `8080` | Host port, always on `127.0.0.1` |
| `IMF_ENV_FILE` | compose | `.env` | Env file passed to the container |
| `IMF_KUBECONFIG_FILE` | compose | `./imf-control-plane.kubeconfig` | Host kubeconfig to mount, once the `volumes` lines are uncommented |
| `IMF_EDGE_BIND`, `IMF_EDGE_PORT` | compose, `edge` profile | `127.0.0.1`, `8081` | Where the nginx edge listens |
| `IMF_LISTEN_HOST`, `IMF_LISTEN_PORT` | container | `0.0.0.0`, `8080` | Listen address inside the container |

## How status is read

### Data source and profile

- **`simulated` mode.** Every page is served by mock providers from `src/mocks`, and no
  network calls are made. The data is illustrative, not product truth; the header badge
  always says which mode is active.
- **`live` mode.** Status is read when a page loads:
  - with the **`docker` profile**, from the LiteLLM gateway and HTTP probes; the
    Kubernetes API is never called;
  - with the **`kubernetes` profile**, additionally from the Kubernetes API (workloads,
    RayCluster, Ray pods).

One reading is shared by every section of a page and reused for `IMF_SNAPSHOT_TTL_MS`.
In live mode, `Refresh status` in the header reloads the page.

### Serving layer

The browser only talks to the control plane's own origin. It needs no cross-origin
access, no certificate trust and no credential. The serving layer (`vite.proxy.ts`,
used by the dev server, preview and the container) provides:

| Path | Target | What is forwarded |
|---|---|---|
| `/config.json` | Rendered from the variables in `config.allowlist.json` | — |
| `/proxy/litellm` | `IMF_LITELLM_URL` | `/health`, `/health/readiness`, `/v1/models`; projected to the fields the UI uses: `/v1/model/info` (model name, mode), `/v1/mcp/server` (id, name, alias), `/v1/mcp/server/health` (id, status), `/v1/mcp/tools` (tool names). Key attached |
| `/proxy/flowise` | `IMF_FLOWISE_URL` | `/` |
| `/proxy/langfuse` | `IMF_LANGFUSE_URL` | `/api/public/health` |
| `/proxy/grafana` | `IMF_GRAFANA_URL` | `/api/health` |
| `/proxy/langflow` | `IMF_LANGFLOW_URL` | `/health` |
| `/proxy/ray` | `IMF_RAY_DASHBOARD_URL` | `/api/version` |
| `/proxy/dashboard` | `IMF_KUBERNETES_DASHBOARD_URL` | `/` |
| `/proxy/pgadmin` | `IMF_PGADMIN_URL` | `/misc/ping` |
| `/proxy/mcp-search`, `/proxy/mcp-media`, `/proxy/mcp-curation` | `IMF_MCP_SEARCH_URL`, `IMF_MCP_MEDIA_URL`, `IMF_MCP_CURATION_URL` | `/health` |
| `/k8s` | Kubernetes API (`kubernetes` profile only) | List calls for deployments, statefulsets, daemonsets, pods and `ray.io` rayclusters, in one namespace or cluster-wide |

The rules are:

- Only `GET` and `HEAD` are accepted, and only the exact paths above are forwarded.
- `/proxy` forwards no query string.
- `/k8s` accepts exactly one `labelSelector` parameter and nothing else, so no `watch`.
- Requests with dot segments, duplicate slashes or encoded separators are refused.
- `/k8s` responses are reduced on the server to names, namespaces, labels, replica
  counts and status (see [Security](#security)).
- A service with no URL answers `404` instead of falling through to the app page.

When the server cannot reach a service, it answers `502` with an `X-IMF-Proxy-Error`
header (e.g. `ECONNREFUSED`, `ENOTFOUND`, or a TLS certificate error). The UI shows that
as `Unavailable` with the reason, e.g. "Unreachable: connection refused".

### What each profile can observe

| Component | `docker` profile | `kubernetes` profile |
|---|---|---|
| LiteLLM and its models | Gateway readiness, model list, per-model health | Same, plus workload replicas |
| Flowise, Langfuse, Grafana, Kubernetes Dashboard | HTTP probe of the URL | Workload replicas, refined by the probe when a URL is set |
| Langflow, pgAdmin | HTTP probe | HTTP probe |
| MCP servers | Servers registered in LiteLLM, with LiteLLM's health check and tool count; direct HTTP probe as fallback | The same |
| Ray | Dashboard probe only; head and worker state `Unknown` | `RayCluster` status and Ray pods, refined by the dashboard probe |
| PostgreSQL/pgvector, LiteLLM storage | From LiteLLM's `/health/readiness` (`db: connected`) | Workload replicas |
| MCP search index | The search server's `/health` probe (it queries its database) | The same probe |
| Redis, other component storage | `Unknown`: TCP services, the control plane only probes HTTP. Redis is labelled as unused by Intel Media AI Framework | Workload replicas |
| Prometheus, Alertmanager, Loki, OTel Collector, MinIO | `Unknown`: no HTTP health endpoint exposed | Workload replicas |

The rules combining these sources live in `src/providers/http/deriveStatus.ts` and
`src/providers/http/componentStatus.ts`. Every page uses them, so the Overview, the
domain pages and the Configuration preview never disagree.

- A probe that answers `2xx`, `401`, `403` or a redirect means the service is serving.
  `404` is `Degraded`, and `5xx` or no answer is `Unavailable`.
- Workload and probe together report the more severe of the two.
- Under Kubernetes, a running workload whose URL is blank still reports its workload
  state; only the `Open` button is disabled. If the cluster cannot be read and there
  is no URL, the result is `Unknown`, not `Not configured`.
- Langflow is not part of the Intel Media AI Framework deployment. With a URL it is always `External`, and
  the probe only refines its summary. Without a URL it is `Not configured`.

### Kubernetes lookups

Under the `kubernetes` profile each component is found by **label selector**, not by
object name, so Helm release renames do not break status. The control plane lists the
Deployments, StatefulSets and DaemonSets that match, and reports the worst state among
them:

- all replicas ready is `Ready`;
- some ready is `Degraded`;
- none ready while some are desired is `Unavailable`;
- nothing matched, or scaled to zero, is `Not configured`;
- a failed read is `Unknown`.

Components with the same namespace and selector share one query.

The defaults below were derived from the toolkit's charts and playbooks (see
[toolkit reference](#enterprise-agent-toolkit-reference)). Override them per deployment:

```bash
IMF_K8S_<KEY>_NAMESPACE=<namespace, or * for all namespaces>
IMF_K8S_<KEY>_SELECTOR=<Kubernetes label selector>
```

| Component | `<KEY>` | Default namespace | Default selector |
|---|---|---|---|
| LiteLLM | `LITELLM` | `genai-gateway` | `app=litellm` |
| LiteLLM storage | `LITELLM_STORAGE` | `genai-gateway` | `app.kubernetes.io/instance=genai-gateway,app.kubernetes.io/name in (postgresql,redis)` |
| Langfuse | `LANGFUSE` | `genai-gateway` | `app.kubernetes.io/name=genai-gateway-trace` |
| Flowise | `FLOWISE` | `flowise` | `app.kubernetes.io/instance=flowise,app.kubernetes.io/component in (flowise,worker)` |
| Flowise storage | `FLOWISE_STORAGE` | `flowise` | `app.kubernetes.io/instance=flowise,app.kubernetes.io/name in (postgresql,redis)` |
| Grafana | `GRAFANA` | `observability` | `app.kubernetes.io/name=grafana` |
| Prometheus | `PROMETHEUS` | `observability` | `app.kubernetes.io/name=prometheus` |
| Alertmanager | `ALERTMANAGER` | `observability` | `app.kubernetes.io/name=alertmanager` |
| Loki | `LOKI` | `observability` | `app.kubernetes.io/name=loki,app.kubernetes.io/component in (write,read,backend)` |
| OpenTelemetry Collector | `OTEL_COLLECTOR` | `observability` | `app.kubernetes.io/name=otelcol-logs` |
| MinIO (Loki storage) | `MINIO` | `observability` | `app=minio,release=logs-stack` |
| KubeRay operator | `KUBERAY_OPERATOR` | `ray-system` | `app.kubernetes.io/name=kuberay-operator` |
| PostgreSQL / pgvector | `PGVECTOR` | `pgvector` | `app.kubernetes.io/name=pgvector` |
| Redis | `REDIS` | `redis` | `app=redis-stack-server` |
| Kubernetes Dashboard | `KUBERNETES_DASHBOARD` | `kube-system` | `k8s-app=kubernetes-dashboard` |
| Ray cluster | `RAY` | `ray-system` | none: the first `RayCluster` in the namespace |

Notes:

- **Labels.** Selectors match labels on the workload object, not on its pods. Several
  toolkit charts use legacy `app=` labels rather than `app.kubernetes.io/name`. The
  shared postgresql and redis subcharts are told apart by release instance. Langfuse's
  own MinIO and the Loki canary are deliberately not matched.
- **Ray.**
  - Readiness comes from the `RayCluster` status: whether the head pod is ready, and
    the ready worker count.
  - Head and worker pods are counted from the pods labelled `ray.io/cluster=<name>` and
    `ray.io/node-type`.
  - No `RayCluster` found is `Not configured`; a failed read is `Unknown`.
- **Overrides.** A namespace override must be a valid namespace name or `*`.

### Kubernetes access

The server reads the **current context** of the kubeconfig. Only the first file in
`KUBECONFIG` is used.

- **Supported:** client certificates and bearer tokens, inline or as file paths.
- **Not supported:** exec plugins, cloud auth-provider logins, and the in-cluster
  ServiceAccount token (that comes with Helm).
- **Server certificate:** verified against the context's CA.
  `insecure-skip-tls-verify: true` in the kubeconfig is honoured, but not recommended.

Do not use a cluster-admin kubeconfig beyond a local test. Instead, create the read-only
identity in `deploy/kubernetes/control-plane-rbac.yaml`. It can list only the resources
above: no `get`, no `watch`, no secrets, no writes. Build a kubeconfig for it:

```bash
kubectl apply -f deploy/kubernetes/control-plane-rbac.yaml
TOKEN=$(kubectl create token imf-control-plane -n imf-control-plane --duration=24h)
SERVER=$(kubectl config view --minify -o jsonpath='{.clusters[0].cluster.server}')
kubectl config view --minify --raw \
  -o jsonpath='{.clusters[0].cluster.certificate-authority-data}' | base64 -d > ca.crt

export KUBECONFIG=$PWD/imf-control-plane.kubeconfig
kubectl config set-cluster media-ai --server="$SERVER" --certificate-authority=ca.crt --embed-certs
kubectl config set-credentials media-ai --token="$TOKEN"
kubectl config set-context media-ai --cluster=media-ai --user=media-ai
kubectl config use-context media-ai
kubectl auth can-i list secrets -A   # expect: no
```

`kubectl create token` issues a short-lived token; create a new one when it expires.
Keep the kubeconfig out of the repository (`*.kubeconfig` is in `.gitignore`).

### Known limits

- Ray **jobs** are reported as `Unknown`. Listing them needs the Ray dashboard API,
  which the toolkit does not expose through an ingress.
- MCP tools are counted from LiteLLM's tool list, so a server not registered in LiteLLM
  shows no tool count: listing its tools directly needs an MCP `tools/list` call, a
  `POST`, which the read-only proxy does not forward.
- LiteLLM router aliases cannot be health checked; the gateway rejects them with
  `Unmapped LLM provider`. They are reported as `Unknown`, not as failures.
- The Configuration page lists the toolkit's configuration file names for
  orientation only. The control plane does not read or modify them.

## Status vocabulary

`Ready`, `Degraded`, `Unavailable`, `Not configured`, `Unknown`, `External`. Status is
always shown as text plus an indicator, never by colour alone.

| Status | Meaning in live mode |
|---|---|
| `Ready` | All expected replicas are ready, or the service answered successfully |
| `Degraded` | Running but not fully usable, e.g. a partial rollout, or a Ray head with no workers |
| `Unavailable` | Expected to be running but not serving, unreachable, or answering with a server error |
| `Not configured` | Nothing is deployed, or no URL is configured |
| `Unknown` | The source could not be read, or cannot be observed under this profile. Never replaced by an optimistic value |
| `External` | Owned outside the Intel Media AI Framework deployment, so Intel Media AI Framework does not assert its health |

## Architecture

```text
pages / shared components
    -> src/services (domain contracts)
        -> src/providers/mock  (simulated mode)  -> src/mocks
        -> src/providers/http  (live mode)       -> serving layer -> platform
```

| Path | Responsibility |
|---|---|
| `src/main.tsx` | Loads `/config.json`, then the app, or shows the configuration error screen |
| `src/app` | Shell, navigation, routes, configuration error screen |
| `src/pages`, `src/components` | One component per route; shared presentation components |
| `src/config/runtimeConfig.ts` | The only configuration boundary in the browser |
| `src/services` | Domain contracts; `createServices.ts` is the only place choosing mock or live providers |
| `src/providers/mock`, `src/mocks` | Simulated mode and its editable sample data |
| `src/providers/http` | Live mode: gateway, Kubernetes and probe clients, status rules, component lookups (`clusterCatalog.ts`) |
| `src/types`, `src/hooks` | Domain types; async loading and retry |
| `vite.proxy.ts` | Serving layer: `/config.json`, proxy allowlist, key injection, `/k8s` trimming. **The security boundary** |
| `config.allowlist.json` | Variables the browser may see |
| `Dockerfile`, `compose.yaml`, `compose.host-network.yaml`, `deploy/` | Container, compose files, nginx edge, Kubernetes RBAC |

Pages never import `src/mocks` or a provider directly, and only `runtimeConfig.ts`
reads `import.meta.env`, so the data source can be swapped in one place.

## Container

The image builds the UI and serves it with the same serving layer (`vite preview` with
`vite.proxy.ts`), so every rule above applies unchanged. Nothing environment-specific is
baked into the image. `.dockerignore` keeps `.env*` files and kubeconfigs out of the
build context.

A populated `.env` holds the LiteLLM key. When archiving this folder, leave out `.env`,
`.env.local` and `node_modules/`.

```bash
cp .env.example .env          # fill in as described in Configuration
docker compose up -d --build  # http://127.0.0.1:8080
docker compose logs -f control-plane
docker compose down
```

- **Hardening.** The container runs as the non-root `node` user, with a read-only root
  filesystem, all Linux capabilities dropped and `no-new-privileges`.
- **Health check.** It fetches `/config.json`.
- **Ports.** It is published on `127.0.0.1` only.
- **Size.** The image is about 500 MB, because `vite preview` needs the build
  toolchain.

### Reaching the services

Each service URL is used by the browser *and* by the container, so it must resolve
from both.

- **Default (bridge network).** Use the host's IP or DNS name, e.g.
  `IMF_LITELLM_URL=http://192.0.2.10:4000`. Inside the container, `localhost` is the
  container itself.
- **Services bound to the host's loopback** cannot be reached from a bridge network.
  For example, a Langflow on `127.0.0.1:7860`, or the toolkit's Flowise with its
  default `FLOWISE_BIND_ADDR=127.0.0.1`. Either bind them to the host IP, or share the
  host network, which also allows `localhost` URLs:

  ```bash
  docker compose -f compose.yaml -f compose.host-network.yaml up -d --build
  ```

  The control plane then listens on the host's `127.0.0.1:${IMF_CP_PORT}`. The `edge`
  profile does not work in this mode.

### Kubernetes profile in the container

1. Uncomment `volumes` in `compose.yaml`. It mounts `IMF_KUBECONFIG_FILE` read-only at
   `/run/imf/kubeconfig`.
2. Set `KUBECONFIG=/run/imf/kubeconfig` in `.env`.

The kubeconfig's `server` must be reachable from the container. A
`https://127.0.0.1:...` address, as written by kind or minikube, points at the
container itself. The Docker socket is never mounted.

### Optional edge (nginx)

```bash
docker compose --profile edge up -d   # http://127.0.0.1:8081
```

`deploy/nginx/edge.conf` is a plain reverse proxy in front of the control plane. It adds
`X-Content-Type-Options`, `X-Frame-Options` and `Referrer-Policy` headers. Every rule
stays in the control-plane container, so nothing is duplicated in nginx, and the edge
is where TLS and a login will be added later.

### Not production-ready yet

These are deferred on purpose, because the control plane is not exposed during
development:

- **No login.** Anyone who can reach the control plane sees everything it shows.
- **The edge is HTTP only.** TLS is to be added in `deploy/nginx/edge.conf`.
- **`vite preview` is a development-grade server.** It stays on loopback or behind the
  edge. If it is ever replaced, the replacement must keep every rule in
  `vite.proxy.ts`: the proxy allowlist, key injection, `/k8s` response trimming and
  `X-IMF-Proxy-Error`.
- **No Helm chart yet.** In a cluster, the control plane would use a mounted
  ServiceAccount token instead of a kubeconfig.

## Security

**The control plane has no login.** Keep it on loopback or a trusted network, or behind
an authenticating edge. A login is required before any write capability is added.

| Asset | Protection |
|---|---|
| LiteLLM key | Server only. Attached only to the allowlisted LiteLLM read paths. Never in `/config.json` or the bundle. The gateway's admin API is not reachable |
| Kubernetes credentials | Server only. Use the read-only ServiceAccount. The API server certificate is verified |
| Secrets inside workloads | `/k8s` responses are reduced on the server to names, namespaces, labels, replica counts and status. Workload and pod specs, including container environment variables that often hold plain-text passwords, never reach the browser |
| Services behind the proxy | Read-only: `GET`/`HEAD`, exact-path allowlist, no query strings, normalised paths only. Kubernetes: list calls only, one `labelSelector`, no `watch` |
| Upstream connections | TLS certificates are verified. Private CAs go in `NODE_EXTRA_CA_CERTS`. `IMF_TLS_INSECURE_SKIP_VERIFY=true` logs a warning |
| The browser | Service URLs must be `http(s)`, so a configuration value cannot become a `javascript:` link. Links open with `rel="noreferrer noopener"`. Nothing is kept in browser storage |
| The host | No Docker socket mount. The container is non-root, read-only, with no capabilities, published on `127.0.0.1` |

Rules for contributors:

- **`/config.json` is public.** Add a variable to `config.allowlist.json` only if
  anyone who can load the page may read it. Never add a credential.
- **Every proxied path is a capability.** Add one to `UPSTREAMS` or `KUBERNETES_READS`
  in `vite.proxy.ts` only if it is a read. If the UI needs a new Kubernetes field,
  extend `projectKubernetesList` rather than forwarding whole objects. LiteLLM admin
  reads go through `LITELLM_PROJECTIONS` for the same reason: they carry credentials.
- **No credentials in the repository.** Never commit a populated env file or a
  kubeconfig; `.env.example` holds blank values. The UI shows credential *references*
  only.

Residual risks, accepted for now:

- Anyone who can load the page sees:
  - the service URLs in `/config.json`;
  - the model names, backend addresses and error messages in LiteLLM's `/health` and
    `/v1/models` responses;
  - the names of the MCP servers and tools registered in LiteLLM;
  - the names, labels and replica counts of workloads the ServiceAccount can list.
- The ClusterRole is bound cluster-wide. To narrow it, bind it per namespace with
  RoleBindings; the default lookups are all namespaced, but a `*` namespace override
  would then fail and report `Unknown`.

## Enterprise Agent Toolkit reference

These facts about the toolkit (`intel/enterprise-agent-toolkit`) matter to the
control plane and the future Intel Media AI Framework master setup script.

**Docker deployment** (`docker/docker-compose.yml`, `docker/deploy.sh`,
`docker/config.cfg`):

| Service | Host port | Notes |
|---|---|---|
| LiteLLM | `4000` | |
| Flowise | `3000` | Binds to `127.0.0.1` by default (`FLOWISE_BIND_ADDR`) |
| Langfuse web | `3002` | |
| MinIO console | `9001` | |
| PostgreSQL (pgvector) | `5432` | TCP; not probed by the control plane |
| Redis | `6379` | TCP; not probed by the control plane |
| vLLM | per model | Generated at deploy time into a separate compose file |

**Kubernetes deployment** (`core/helm-charts`, `core/playbooks`, `plugins/agenticai`,
configured through `core/inventory/agentic-config.cfg`, `kuberay-config.yaml` and
`hosts.yaml`):

- **Grafana** is served under the `/observability` path on the shared host, and the
  **Kubernetes Dashboard** under `/dashboard`. Service URLs may include these paths.
- **Langfuse** is served on its own host (`trace-<host>`), and **Flowise** on
  `flowise-<host>`.
- **The Ray dashboard** has no ingress; it is reachable in the cluster or through a
  port-forward.
- **The Kubernetes Dashboard** is a Kubespray add-on in `kube-system`, not deployed by
  the toolkit's own charts.
- **Loki and OTel Collector** chart versions are not pinned in the toolkit, so their
  labels may drift between deployments.
- **Langflow and pgAdmin** are not part of the toolkit; Intel Media AI Framework deploys both as optional extras.

## Decisions

| Decision | Reason |
|---|---|
| Configuration is read at runtime from `/config.json` | `VITE_*` values are fixed at build time; one image must run in any environment |
| One URL per service, blank means not deployed, no enable flags | The Intel Media AI Framework master setup script (or a person, until it exists) only has to slot in URLs; the toolkit decides what is deployed |
| The platform profile is set explicitly | Docker and Kubernetes offer different status sources; guessing would produce wrong states |
| Kubernetes components are found by label selector, with per-component overrides | Survives Helm release renames; the target is a real multi-node Kubernetes showcase |
| The browser never holds a credential; the server holds keys and filters responses | The page has no login, so anything sent to the browser must be public |
| No Docker socket mount, ever | It would give root on the host to a web-facing service |
| TCP services report `Unknown` under Docker, except PostgreSQL, read through LiteLLM's readiness (2026-10-22) | Honest over optimistic; TCP checks were not worth the added surface for V0. LiteLLM already reports its database connection |
| Simulated mode is kept | A fallback for design work and demos without a platform |
| `vite preview` serves the container for now; nginx is an optional edge in front | One implementation of the rules; the edge adds TLS and a login later without duplicating them |
| Configuration editing and toolkit restart go through a separate host service | A container cannot, and should not, modify the host; see below |

## Deferred work

**Editing toolkit configuration and restarting it.** Designed, not built. A small
backend service, the "toolkit host service", will be installed on the machine that
deploys the toolkit by the Intel Media AI Framework master setup script, not by this compose file:

- on the Docker host, for the `docker` profile;
- on the deployment machine, for `kubernetes`.

How a change would work:

1. The control plane's server calls the host service over HTTP, with a token only the
   server holds.
2. The host service validates the change against an allowlist of editable fields,
   backs up and edits the toolkit's own configuration file, and runs the toolkit's own
   deploy script.
3. It checks health and reports progress as a job.

Prerequisites:

1. A login for the control plane.
2. The toolkit team's list of editable fields, with types, effects, dependencies and
   whether each needs a restart.

These must be checked on a real deployment:

- which settings apply without a restart;
- whether the toolkit's scripts are safe to re-run, and can restart one part at a time;
- the downtime a restart causes;
- whether rollback works.

**Also deferred:** TLS and a login at the edge, a Helm chart (with in-cluster
ServiceAccount token), TCP checks for PostgreSQL and Redis, and automated tests.

**Not planned for V0:**

- workload management;
- installation or updates;
- access control and publishing workflows;
- pipeline registry data, MCP tool listings and Ray job listings;
- duplicating Grafana or Langfuse views.
