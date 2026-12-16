// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { runtimeConfig } from "../../config/runtimeConfig";

/**
 * Minimal fetch helpers for the live providers.
 *
 * Every request goes through a reverse proxy path rather than an absolute
 * upstream URL. That keeps the browser on a single origin, so TLS trust and
 * cross-origin rules are handled once by the proxy instead of per request.
 */

export class HttpError extends Error {
  readonly status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "HttpError";
    this.status = status;
  }
}

/** Set by the proxy when it could not reach the upstream at all. */
const PROXY_ERROR_HEADER = "X-IMF-Proxy-Error";

const CONNECTION_ERRORS: Record<string, string> = {
  ECONNREFUSED: "connection refused",
  ENOTFOUND: "host not found",
  EAI_AGAIN: "host name lookup failed",
  ETIMEDOUT: "connection timed out",
  ECONNRESET: "connection reset",
  EHOSTUNREACH: "host unreachable",
};

/** Node TLS errors: the service is up but its certificate is not trusted. */
const CERTIFICATE_ERROR = /CERT|SELF_SIGNED|UNABLE_TO_VERIFY|UNABLE_TO_GET_ISSUER|ERR_TLS/;

/** Human-readable reason when the proxy could not reach the upstream. */
function proxyFailure(response: Response): string | undefined {
  const code = response.headers.get(PROXY_ERROR_HEADER);
  if (!code) return undefined;
  if (CERTIFICATE_ERROR.test(code)) {
    return `Unreachable: TLS certificate not trusted (${code}); see NODE_EXTRA_CA_CERTS in the README`;
  }
  return `Unreachable: ${CONNECTION_ERRORS[code] ?? code.toLowerCase()}`;
}

function withTimeout(): { signal: AbortSignal; cancel: () => void } {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), runtimeConfig.api.requestTimeoutMs);
  return { signal: controller.signal, cancel: () => clearTimeout(timer) };
}

export async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const { signal, cancel } = withTimeout();
  try {
    const response = await fetch(path, { ...init, signal });
    const unreachable = proxyFailure(response);
    if (unreachable) throw new HttpError(unreachable);
    if (!response.ok) {
      throw new HttpError(`Request to ${path} failed with HTTP ${response.status}`, response.status);
    }
    return (await response.json()) as T;
  } catch (cause) {
    if (cause instanceof HttpError) throw cause;
    const reason = signal.aborted ? "Request timed out" : cause instanceof Error ? cause.message : String(cause);
    throw new HttpError(`Request to ${path} failed: ${reason}`);
  } finally {
    cancel();
  }
}

export interface ReachabilityResult {
  reachable: boolean;
  status?: number;
  error?: string;
  /** No URL is configured, so no request was made. */
  notConfigured?: boolean;
}

export const NOT_CONFIGURED: ReachabilityResult = Object.freeze({
  reachable: false,
  notConfigured: true,
});

/** Why a source could not be read, kept so the UI can explain it. */
export interface SourceError {
  status?: number;
  message: string;
}

export function toSourceError(cause: unknown): SourceError {
  if (cause instanceof HttpError) {
    return { status: cause.status, message: cause.message };
  }
  return { message: cause instanceof Error ? cause.message : String(cause) };
}

/**
 * Check whether a proxied destination responds.
 *
 * The response body is ignored on purpose. Only the fact that the upstream
 * answered, and with which status, is relevant to a status badge.
 */
export async function probeReachability(path: string): Promise<ReachabilityResult> {
  const { signal, cancel } = withTimeout();
  try {
    const response = await fetch(path, {
      method: "GET",
      signal,
      redirect: "manual",
    });
    const unreachable = proxyFailure(response);
    if (unreachable) return { reachable: false, error: unreachable };
    return { reachable: true, status: response.status };
  } catch (cause) {
    const reason = cause instanceof Error ? cause.message : String(cause);
    return {
      reachable: false,
      error: signal.aborted ? "Request timed out" : reason,
    };
  } finally {
    cancel();
  }
}

/** Build a path under the integration proxy base, e.g. `/proxy/grafana/api/health`. */
export function proxyPath(segment: string, suffix = ""): string {
  const base = runtimeConfig.api.basePath.replace(/\/+$/, "");
  const tail = suffix.startsWith("/") || suffix === "" ? suffix : `/${suffix}`;
  return `${base}/${segment}${tail}`;
}

/** Build a path under the Kubernetes API proxy base. */
export function kubernetesPath(suffix: string): string {
  const base = runtimeConfig.api.kubernetesBasePath.replace(/\/+$/, "");
  return `${base}${suffix.startsWith("/") ? suffix : `/${suffix}`}`;
}
