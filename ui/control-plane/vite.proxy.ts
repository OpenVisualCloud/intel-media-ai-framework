// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import https from "node:https";
import { createHash, createHmac, randomBytes, timingSafeEqual } from "node:crypto";
import { ServerResponse, type IncomingMessage } from "node:http";
import type { Plugin, ProxyOptions } from "vite";
import { parse as parseYaml } from "yaml";

/**
 * Development serving layer.
 *
 * Provides the same browser-visible contract the production container will:
 *
 *   /config.json          runtime configuration rendered from IMF_* values
 *   /proxy/<service>/...  read-only, allowlisted calls to platform services
 *   /k8s/...              read-only, allowlisted Kubernetes API calls (kept
 *                         for a later release, never served in this one:
 *                         see KUBERNETES_PROFILE_ENABLED)
 *
 * The browser only ever talks to this origin, which removes cross-origin
 * restrictions, self-signed certificate prompts, and any need for the browser
 * to hold a credential.
 */

export type ServingEnv = Record<string, string | undefined>;

function pick(source: unknown, keys: string[]) {
  if (!source || typeof source !== "object") return undefined;
  const record = source as Record<string, unknown>;
  return Object.fromEntries(keys.filter((key) => key in record).map((key) => [key, record[key]]));
}

function list(source: unknown): unknown[] {
  return Array.isArray(source) ? source : [];
}

/**
 * LiteLLM admin reads, answered with only the fields the UI uses. The full
 * responses carry MCP server credentials and headers, and model backend keys.
 */
const LITELLM_PROJECTIONS: Record<string, (body: unknown) => unknown> = {
  "/v1/mcp/server": (body) => list(body).map((server) => pick(server, ["server_id", "server_name", "alias"])),
  "/v1/mcp/server/health": (body) => list(body).map((server) => pick(server, ["server_id", "status"])),
  "/v1/mcp/tools": (body) => ({
    tools: list((body as { tools?: unknown } | null)?.tools).map((tool) => pick(tool, ["name"])),
  }),
  "/v1/model/info": (body) => ({
    data: list((body as { data?: unknown } | null)?.data).map((model) => ({
      ...pick(model, ["model_name"]),
      model_info: pick((model as { model_info?: unknown } | null)?.model_info, ["mode"]),
    })),
  }),
};

/**
 * Services reachable through /proxy. By default the URL is the same one the UI
 * links to (`urlEnv`), so one variable per service drives both the browser
 * "Open" link and the server-side status probe. In Docker bridge deployments,
 * set the optional `internalUrlEnv` to reach the service over container DNS
 * while keeping `urlEnv` as a browser-reachable `http://localhost:...` link.
 *
 * `paths` is a security boundary, not a convenience: only these exact paths
 * are forwarded. LiteLLM in particular receives the gateway key from this
 * layer, so forwarding its whole prefix would expose the admin API.
 */
export const UPSTREAMS: Record<
  string,
  { urlEnv: string; internalUrlEnv?: string; paths: string[]; kubernetesOnly?: boolean }
> = {
  litellm: {
    urlEnv: "IMF_LITELLM_URL",
    internalUrlEnv: "IMF_LITELLM_INTERNAL_URL",
    paths: ["/health", "/health/readiness", "/v1/models", ...Object.keys(LITELLM_PROJECTIONS)],
  },
  flowise: { urlEnv: "IMF_FLOWISE_URL", paths: ["/"] },
  langfuse: { urlEnv: "IMF_LANGFUSE_URL", paths: ["/api/public/health"] },
  grafana: { urlEnv: "IMF_GRAFANA_URL", paths: ["/api/health"] },
  langflow: { urlEnv: "IMF_LANGFLOW_URL", internalUrlEnv: "IMF_LANGFLOW_INTERNAL_URL", paths: ["/health"] },
  ray: { urlEnv: "IMF_RAY_DASHBOARD_URL", paths: ["/api/version"] },
  dashboard: { urlEnv: "IMF_KUBERNETES_DASHBOARD_URL", paths: ["/"], kubernetesOnly: true },
  pgadmin: { urlEnv: "IMF_PGADMIN_URL", internalUrlEnv: "IMF_PGADMIN_INTERNAL_URL", paths: ["/misc/ping"] },
  "mcp-search": { urlEnv: "IMF_MCP_SEARCH_URL", internalUrlEnv: "IMF_MCP_SEARCH_INTERNAL_URL", paths: ["/health"] },
  "mcp-media": { urlEnv: "IMF_MCP_MEDIA_URL", internalUrlEnv: "IMF_MCP_MEDIA_INTERNAL_URL", paths: ["/health"] },
  "mcp-curation": {
    urlEnv: "IMF_MCP_CURATION_URL",
    internalUrlEnv: "IMF_MCP_CURATION_INTERNAL_URL",
    paths: ["/health"],
  },
};

/**
 * Kubernetes API reads the UI performs: list calls, in one namespace or across
 * all of them. Everything else is refused.
 */
const NAMESPACE_SCOPE = "(?:\\/namespaces\\/[a-z0-9-]+)?";
const KUBERNETES_READS = [
  new RegExp(`^\\/api\\/v1${NAMESPACE_SCOPE}\\/pods$`),
  new RegExp(`^\\/apis\\/apps\\/v1${NAMESPACE_SCOPE}\\/(deployments|statefulsets|daemonsets)$`),
  new RegExp(`^\\/apis\\/ray\\.io\\/v1${NAMESPACE_SCOPE}\\/rayclusters$`),
];

/**
 * The only query parameter forwarded to the Kubernetes API. Anything else,
 * notably `watch`, is refused, so every call is a bounded list.
 */
const KUBERNETES_QUERY_PARAMS = new Set(["labelSelector"]);

/**
 * Set when the proxy itself could not reach an upstream, so the UI can tell
 * "nothing is listening" apart from "the service answered with an error".
 * The production serving layer sets the same header.
 */
export const PROXY_ERROR_HEADER = "X-IMF-Proxy-Error";

/** Answer upstream connection failures explicitly instead of a bare 502. */
const reportUpstreamFailure: NonNullable<ProxyOptions["configure"]> = (proxy) => {
  proxy.on("error", (error: NodeJS.ErrnoException, _req, res) => {
    if (!(res instanceof ServerResponse) || res.headersSent || res.writableEnded) {
      return;
    }
    res.writeHead(502, {
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
      [PROXY_ERROR_HEADER]: error.code ?? "UPSTREAM_ERROR",
    });
    res.end(JSON.stringify({ error: "Upstream unreachable" }));
  });
};

function value(env: ServingEnv, key: string | undefined): string | undefined {
  const raw = key ? env[key]?.trim() : undefined;
  return raw ? raw : undefined;
}

function normaliseBase(base: string): string {
  return base.endsWith("/") ? base : `${base}/`;
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

interface ConfigAllowlist {
  keys: string[];
  patterns: string[];
}

/**
 * Render config.json from the environment.
 *
 * `config.allowlist.json` names the only variables that may reach the browser.
 * Anything else, including every credential, is never exposed.
 */
export function renderRuntimeConfig(env: ServingEnv, root: string): string {
  const allowlist = JSON.parse(fs.readFileSync(path.join(root, "config.allowlist.json"), "utf8")) as ConfigAllowlist;
  const patterns = allowlist.patterns.map((pattern) => new RegExp(pattern));

  const published: Record<string, string> = {};
  for (const key of Object.keys(env).sort()) {
    const allowed = allowlist.keys.includes(key) || patterns.some((re) => re.test(key));
    const setting = value(env, key);
    if (allowed && setting !== undefined) published[key] = setting;
  }
  return JSON.stringify(published, null, 2);
}

interface KubeCredentials {
  server: string;
  ca?: Buffer;
  cert?: Buffer;
  key?: Buffer;
  token?: string;
  insecure: boolean;
}

interface KubeConfig {
  "current-context"?: string;
  contexts?: { name: string; context: { cluster: string; user: string } }[];
  clusters?: { name: string; cluster: Record<string, unknown> }[];
  users?: { name: string; user?: Record<string, unknown> }[];
}

/**
 * Read the credentials of the kubeconfig's current context.
 *
 * Supported: client certificates and bearer tokens, inline (`*-data`) or as
 * file paths. Exec plugins and auth providers (cloud logins) are not: use a
 * token-based kubeconfig for a read-only service account instead. The
 * list-only RBAC manifest for it, deploy/kubernetes/control-plane-rbac.yaml,
 * was removed with the Kubernetes profile; it is in git history before
 * Docker Compose became the only deployment.
 */
function readKubeCredentials(env: ServingEnv): KubeCredentials | undefined {
  const configPath = value(env, "KUBECONFIG")?.split(path.delimiter)[0] ?? path.join(os.homedir(), ".kube", "config");

  let config: KubeConfig;
  try {
    config = parseYaml(fs.readFileSync(configPath, "utf8")) as KubeConfig;
  } catch (cause) {
    console.warn(`[Intel Media AI Framework] Could not read kubeconfig ${configPath}: ${String(cause)}`);
    return undefined;
  }

  const context = config.contexts?.find((entry) => entry.name === config["current-context"])?.context;
  const cluster = config.clusters?.find((entry) => entry.name === context?.cluster)?.cluster;
  const user = config.users?.find((entry) => entry.name === context?.user)?.user;
  if (!context || !cluster || !user) {
    console.warn(`[Intel Media AI Framework] kubeconfig ${configPath} has no usable current context.`);
    return undefined;
  }

  const dir = path.dirname(configPath);
  const material = (entry: Record<string, unknown>, field: string): Buffer | undefined => {
    const inline = entry[`${field}-data`];
    if (typeof inline === "string") return Buffer.from(inline, "base64");
    const file = entry[field];
    if (typeof file === "string") return fs.readFileSync(path.resolve(dir, file));
    return undefined;
  };

  const tokenFile = user.tokenFile;
  const token =
    typeof user.token === "string"
      ? user.token
      : typeof tokenFile === "string"
        ? fs.readFileSync(path.resolve(dir, tokenFile), "utf8").trim()
        : undefined;

  const credentials: KubeCredentials = {
    server: value(env, "IMF_K8S_API_URL") ?? String(cluster.server ?? ""),
    ca: material(cluster, "certificate-authority"),
    cert: material(user, "client-certificate"),
    key: material(user, "client-key"),
    token,
    insecure: cluster["insecure-skip-tls-verify"] === true,
  };

  if (!credentials.server || (!credentials.token && !credentials.cert)) {
    console.warn(
      `[Intel Media AI Framework] kubeconfig context "${config["current-context"]}" has no client certificate or token. Exec and auth-provider logins are not supported.`,
    );
    return undefined;
  }
  return credentials;
}

/**
 * Fields the UI reads from Kubernetes list responses. Everything else is
 * dropped before the response leaves the server: workload and pod specs carry
 * container environment variables, which often hold plain-text secrets.
 */
function projectKubernetesList(body: unknown): unknown {
  const items = (body as { items?: unknown[] } | null)?.items ?? [];

  return {
    items: items.map((item) => {
      const { metadata, spec, status } = (item ?? {}) as Record<string, unknown>;
      const workerGroups = (spec as { workerGroupSpecs?: unknown[] } | undefined)?.workerGroupSpecs;
      const conditions = (status as { conditions?: unknown[] } | undefined)?.conditions;
      return {
        metadata: pick(metadata, ["name", "namespace", "labels"]),
        spec: {
          ...pick(spec, ["replicas"]),
          workerGroupSpecs: workerGroups?.map((group) => pick(group, ["replicas", "minReplicas", "maxReplicas"])),
        },
        status: {
          ...pick(status, [
            "replicas",
            "readyReplicas",
            "numberReady",
            "desiredNumberScheduled",
            "phase",
            "state",
            "desiredWorkerReplicas",
            "readyWorkerReplicas",
            "availableWorkerReplicas",
          ]),
          conditions: conditions?.map((condition) => pick(condition, ["type", "status"])),
        },
      };
    }),
  };
}

/** Buffer the upstream response and forward only the projected fields. */
function projectResponse(project: (body: unknown) => unknown, source: string): NonNullable<ProxyOptions["configure"]> {
  return (proxy, options) => {
    reportUpstreamFailure(proxy, options);
    proxy.on("proxyRes", (upstream, _req, res) => {
      const chunks: Buffer[] = [];
      upstream.on("data", (chunk: Buffer) => chunks.push(chunk));
      upstream.on("end", () => {
        const status = upstream.statusCode ?? 502;
        let body = JSON.stringify({ error: `${source} answered HTTP ${status}` });
        if (status < 300) {
          try {
            body = JSON.stringify(project(JSON.parse(Buffer.concat(chunks).toString("utf8"))));
          } catch {
            body = JSON.stringify({ error: `Unreadable ${source} response` });
          }
        }
        res.writeHead(status, {
          "Content-Type": "application/json",
          "Cache-Control": "no-store",
        });
        res.end(body);
      });
    });
  };
}

/**
 * Docker Compose is the only deployment this release offers. The Kubernetes
 * serving code (/k8s reads, the Kubernetes Dashboard probe) is kept for a
 * later release but never mounted, and the kubernetes profile stops the server
 * at start-up instead of running half-configured. Enabling it again means
 * setting this, adding "kubernetes" to ENABLED_PLATFORM_PROFILES in
 * src/config/runtimeConfig.ts, which the browser checks, and publishing
 * IMF_KUBERNETES_DASHBOARD_URL and IMF_K8S_* again in config.allowlist.json.
 */
const KUBERNETES_PROFILE_ENABLED = false;

function usesKubernetes(env: ServingEnv): boolean {
  const kubernetes = value(env, "IMF_PLATFORM_PROFILE")?.toLowerCase() === "kubernetes";
  if (kubernetes && !KUBERNETES_PROFILE_ENABLED) {
    throw new Error(
      "IMF_PLATFORM_PROFILE=kubernetes is not supported in this release: " +
        'Docker Compose is the only deployment. Set it to "docker".',
    );
  }
  return kubernetes;
}

export function createProxyConfig(env: ServingEnv, base: string): Record<string, ProxyOptions> {
  const prefix = normaliseBase(base);
  const proxy: Record<string, ProxyOptions> = {};
  const timeout = Number(value(env, "IMF_REQUEST_TIMEOUT_MS")) || 20000;
  const common = { proxyTimeout: timeout, configure: reportUpstreamFailure };
  // Upstream certificates are verified unless explicitly disabled. Add a
  // private CA with NODE_EXTRA_CA_CERTS rather than turning checks off.
  const verifyTls = value(env, "IMF_TLS_INSECURE_SKIP_VERIFY") !== "true";
  const kubernetes = usesKubernetes(env);
  if (!verifyTls) {
    console.warn(
      "[Intel Media AI Framework] IMF_TLS_INSECURE_SKIP_VERIFY=true: upstream certificates are not verified.",
    );
  }

  for (const [segment, upstream] of Object.entries(UPSTREAMS)) {
    // The link URL turns a service on; the internal URL, when set, is where the server reaches it.
    const link = value(env, upstream.urlEnv);
    const target = link && (value(env, upstream.internalUrlEnv) ?? link);
    if (!target || (upstream.kubernetesOnly && !kubernetes)) continue;

    const route = `${prefix}proxy/${segment}`;
    const apiKey = segment === "litellm" ? value(env, "IMF_LITELLM_API_KEY") : undefined;
    const upstreamOptions = {
      ...common,
      target,
      changeOrigin: true,
      secure: verifyTls,
      headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : undefined,
    };

    // Exact-match routes, registered before the prefix route because Vite uses the first match.
    if (segment === "litellm") {
      for (const [apiPath, project] of Object.entries(LITELLM_PROJECTIONS)) {
        proxy[`^${escapeRegExp(route + apiPath)}$`] = {
          ...upstreamOptions,
          configure: projectResponse(project, "LiteLLM"),
          selfHandleResponse: true,
          rewrite: () => apiPath,
        };
      }
    }

    proxy[route] = {
      ...upstreamOptions,
      rewrite: (requestPath) => requestPath.slice(route.length) || "/",
    };
  }

  if (kubernetes) {
    const credentials = readKubeCredentials(env);
    if (credentials) {
      const route = `${prefix}k8s`;
      proxy[route] = {
        ...common,
        configure: projectResponse(projectKubernetesList, "Kubernetes API"),
        selfHandleResponse: true,
        target: credentials.server,
        changeOrigin: true,
        secure: !credentials.insecure,
        agent: new https.Agent({
          ca: credentials.ca,
          cert: credentials.cert,
          key: credentials.key,
          rejectUnauthorized: !credentials.insecure,
        }),
        headers: credentials.token ? { Authorization: `Bearer ${credentials.token}` } : undefined,
        rewrite: (requestPath) => requestPath.slice(route.length),
      };
    } else {
      console.warn("[Intel Media AI Framework] No usable kubeconfig. Cluster-backed status will report as unknown.");
    }
  }

  return proxy;
}

function refuse(res: ServerResponse, status: number, reason: string): void {
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json");
  res.setHeader("Cache-Control", "no-store");
  res.end(JSON.stringify({ error: reason }));
}

/**
 * One user, "admin", with the password in IMF_CP_PASSWORD. A login sets a
 * signed session cookie that expires after SESSION_HOURS; a restart of the
 * server signs out everyone, as the signing key lives in memory only.
 */
const SESSION_COOKIE = "imf_session";
const SESSION_HOURS = 8;
const sessionKey = randomBytes(32);

function sign(expires: string): string {
  return createHmac("sha256", sessionKey).update(expires).digest("hex");
}

function same(a: string, b: string): boolean {
  // Hashing first gives equal lengths, which timingSafeEqual needs.
  return timingSafeEqual(createHash("sha256").update(a).digest(), createHash("sha256").update(b).digest());
}

export function newSession(now = Date.now()): string {
  const expires = String(now + SESSION_HOURS * 3600_000);
  return `${expires}.${sign(expires)}`;
}

export function validSession(cookieHeader: string | undefined, now = Date.now()): boolean {
  const value = cookieHeader
    ?.split(";")
    .map((part) => part.trim())
    .find((part) => part.startsWith(`${SESSION_COOKIE}=`))
    ?.slice(SESSION_COOKIE.length + 1);
  const [expires = "", signature = ""] = (value ?? "").split(".");
  return /^\d+$/.test(expires) && Number(expires) > now && same(signature, sign(expires));
}

export function validLogin(env: ServingEnv, username: unknown, password: unknown): boolean {
  const expected = value(env, "IMF_CP_PASSWORD");
  return (
    expected !== undefined &&
    typeof username === "string" &&
    typeof password === "string" &&
    same(username, "admin") &&
    same(password, expected)
  );
}

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    let body = "";
    req.on("data", (chunk: Buffer) => {
      body += chunk;
      if (body.length > 4096) req.destroy(new Error("body too large"));
    });
    req.on("end", () => resolve(body));
    req.on("error", reject);
  });
}

/**
 * Serve config.json and enforce the proxy allowlist.
 *
 * Runs before Vite's own proxy, so refused requests never reach an upstream.
 * A refused route answers explicitly instead of falling through to the SPA
 * index page, which would otherwise look like a healthy HTTP 200.
 */
export function imfServingPlugin(
  env: ServingEnv,
  base: string,
  root: string,
  proxy: Record<string, ProxyOptions>,
): Plugin {
  const prefix = normaliseBase(base);

  const middleware = (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const { pathname } = new URL(req.url ?? "/", "http://localhost");
    const cookie = (session: string, maxAge: number) =>
      `${SESSION_COOKIE}=${session}; HttpOnly; SameSite=Strict; Path=${prefix}; Max-Age=${maxAge}`;

    if (pathname === `${prefix}api/login`) {
      if (req.method !== "POST") return refuse(res, 405, "Use POST.");
      readBody(req)
        .then((body) => {
          const { username, password } = JSON.parse(body) as Record<string, unknown>;
          if (!value(env, "IMF_CP_PASSWORD")) return refuse(res, 401, "IMF_CP_PASSWORD is not set.");
          if (!validLogin(env, username, password)) return refuse(res, 401, "Wrong username or password.");
          res.setHeader("Set-Cookie", cookie(newSession(), SESSION_HOURS * 3600));
          res.end();
        })
        .catch(() => refuse(res, 400, 'Send JSON: {"username", "password"}.'));
      return;
    }
    if (pathname === `${prefix}api/logout`) {
      res.setHeader("Set-Cookie", cookie("", 0));
      return res.end();
    }
    const isProtected =
      pathname === `${prefix}api/session` ||
      pathname === `${prefix}config.json` ||
      pathname.startsWith(`${prefix}proxy/`) ||
      pathname === `${prefix}k8s` ||
      pathname.startsWith(`${prefix}k8s/`);
    if (isProtected && !validSession(req.headers.cookie)) {
      return refuse(res, 401, value(env, "IMF_CP_PASSWORD") ? "Sign in first." : "IMF_CP_PASSWORD is not set.");
    }
    if (pathname === `${prefix}api/session`) return res.end();

    if (pathname === `${prefix}config.json`) {
      try {
        const body = renderRuntimeConfig(env, root);
        res.setHeader("Content-Type", "application/json");
        res.setHeader("Cache-Control", "no-store");
        res.end(body);
      } catch (cause) {
        const reason = cause instanceof Error ? cause.message : String(cause);
        refuse(res, 500, `config.json could not be rendered: ${reason}`);
      }
      return;
    }

    const isProxy = pathname.startsWith(`${prefix}proxy/`);
    const isKubernetes = pathname === `${prefix}k8s` || pathname.startsWith(`${prefix}k8s/`);
    if (!isProxy && !isKubernetes) return next();

    // The allowlist is checked against the normalised path, but the proxy
    // forwards the raw one. Refuse anything where the two differ (dot
    // segments, duplicate slashes) so upstream path parsing cannot matter.
    const [rawPath, rawQuery = ""] = (req.url ?? "/").split(/\?(.*)/s);
    if (rawPath !== pathname || /\/\/|%2e|%2f|%5c/i.test(rawPath)) {
      return refuse(res, 400, "Path must be in normalised form.");
    }

    if (req.method !== "GET" && req.method !== "HEAD") {
      return refuse(res, 405, "The control plane only performs read requests.");
    }

    if (isProxy) {
      if (rawQuery !== "") {
        return refuse(res, 400, "Query strings are not forwarded to services.");
      }
      const rest = pathname.slice(`${prefix}proxy/`.length);
      const slash = rest.indexOf("/");
      const segment = slash === -1 ? rest : rest.slice(0, slash);
      const upstreamPath = slash === -1 ? "/" : rest.slice(slash);
      const upstream = UPSTREAMS[segment];

      if (!upstream) return refuse(res, 404, "Unknown service.");
      if (!proxy[`${prefix}proxy/${segment}`]) {
        const reason =
          upstream.kubernetesOnly && !usesKubernetes(env)
            ? "Not part of the Docker Compose installation."
            : `${upstream.urlEnv} is not configured.`;
        return refuse(res, 404, reason);
      }
      if (!upstream.paths.includes(upstreamPath)) {
        return refuse(res, 403, "Path is not on the read allowlist.");
      }
      return next();
    }

    if (!proxy[`${prefix}k8s`]) {
      return refuse(
        res,
        404,
        usesKubernetes(env) ? "Kubernetes API is not configured." : "Not part of the Docker Compose installation.",
      );
    }
    const apiPath = pathname.slice(`${prefix}k8s`.length);
    if (!KUBERNETES_READS.some((pattern) => pattern.test(apiPath))) {
      return refuse(res, 403, "Path is not on the read allowlist.");
    }
    const params = new URLSearchParams(rawQuery);
    const names = [...params.keys()];
    if (names.some((name) => !KUBERNETES_QUERY_PARAMS.has(name)) || new Set(names).size !== names.length) {
      return refuse(res, 403, "Only a single labelSelector parameter is allowed.");
    }
    return next();
  };

  return {
    name: "imf-serving",
    configureServer(server) {
      server.middlewares.use(middleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(middleware);
    },
  };
}
