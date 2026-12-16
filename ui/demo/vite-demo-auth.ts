// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { createHash, createHmac, randomBytes, timingSafeEqual } from "node:crypto";
import type { IncomingMessage, ServerResponse } from "node:http";
import type { Connect, Plugin } from "vite";

/**
 * The demo's login, the same scheme as the control plane's: one user, "admin",
 * with the password in IMF_DEMO_PASSWORD. A login sets a signed session cookie
 * that expires after SESSION_HOURS; a restart signs out everyone, as the
 * signing key lives in memory only. Every route but /login needs the cookie.
 *
 *   GET  /login   -> the sign-in form
 *   POST /login   -> form fields username, password; sets the cookie
 *   GET  /logout  -> clears the cookie
 */
export const SESSION_COOKIE = "imf_demo_session";
const SESSION_HOURS = 8;
const sessionKey = randomBytes(32);

const sign = (expires: string) => createHmac("sha256", sessionKey).update(expires).digest("hex");

// Hashing first gives equal lengths, which timingSafeEqual needs.
const same = (a: string, b: string) =>
  timingSafeEqual(createHash("sha256").update(a).digest(), createHash("sha256").update(b).digest());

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

export function validLogin(expected: string | undefined, username: unknown, password: unknown): boolean {
  return (
    !!expected &&
    typeof username === "string" &&
    typeof password === "string" &&
    same(username, "admin") &&
    same(password, expected)
  );
}

const escape = (text: string) =>
  text.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c] ?? c);

// Lucide icons (as the control plane's login uses), inlined: this page loads no scripts.
const LOCK = '<rect width="18" height="11" x="3" y="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>';
const USER = '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>';
const LOG_IN =
  '<path d="M15 3h4a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-4"/><polyline points="10 17 15 12 10 7"/><line x1="15" x2="3" y1="12" y2="12"/>';
const icon = (size: number, paths: string) =>
  `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths}</svg>`;

function loginPage(response: ServerResponse, status: number, error = ""): void {
  response.statusCode = status;
  response.setHeader("Content-Type", "text/html; charset=utf-8");
  response.setHeader("Cache-Control", "no-store");
  response.end(`<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sign in - Intel Media AI Framework Demo</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center; padding: 0 1rem;
    background: #f8fafc; color: #14181f; font-family: ui-sans-serif, system-ui, sans-serif; }
  main { width: 100%; max-width: 24rem; padding: 2rem; background: #fff; border: 1px solid #dfe3e8; border-radius: 0.75rem;
    box-shadow: 0 1px 2px rgb(0 0 0 / 0.05); }
  .head { display: flex; flex-direction: column; align-items: center; text-align: center; }
  .badge { display: flex; width: 3rem; height: 3rem; align-items: center; justify-content: center; border-radius: 9999px;
    background: rgb(0 84 174 / 0.1); color: #003f83; }
  h1 { margin: 1rem 0 0; font-size: 1.125rem; font-weight: 600; }
  .sub { margin: 0.25rem 0 0; font-size: 0.75rem; color: #5a6472; }
  form { margin-top: 1.5rem; display: grid; gap: 1rem; }
  label { display: block; font-size: 0.875rem; font-weight: 500; }
  .field { position: relative; display: block; margin-top: 0.25rem; }
  .field svg { position: absolute; top: 50%; left: 0.75rem; transform: translateY(-50%); color: #5a6472; pointer-events: none; }
  input { width: 100%; padding: 0.5rem 0.75rem 0.5rem 2.25rem; font: inherit; font-size: 0.875rem; color: #14181f;
    border: 1px solid #dfe3e8; border-radius: 0.375rem; }
  input:focus { outline: none; box-shadow: 0 0 0 2px #0054ae; }
  [role="alert"] { margin: 0; padding: 0.5rem 0.75rem; font-size: 0.875rem; color: #b91c1c; background: #fef2f2;
    border-radius: 0.375rem; box-shadow: inset 0 0 0 1px #fecaca; }
  button { display: flex; width: 100%; align-items: center; justify-content: center; gap: 0.5rem; padding: 0.5rem 0.75rem;
    font: inherit; font-size: 0.875rem; font-weight: 500; color: #fff; background: #0054ae; border: 0; border-radius: 0.375rem;
    cursor: pointer; transition: background-color 0.15s; }
  button:hover { background: #003f83; }
</style></head>
<body><main>
  <div class="head">
    <span class="badge">${icon(22, LOCK)}</span>
    <h1>Sign in to the demo</h1>
    <p class="sub">Intel Media AI Framework</p>
  </div>
  <form method="post" action="/login">
    <label>Username<span class="field">${icon(16, USER)}<input name="username" autocomplete="username" value="admin" required></span></label>
    <label>Password<span class="field">${icon(16, LOCK)}<input name="password" type="password" autocomplete="current-password" required autofocus></span></label>
    ${error ? `<p role="alert">${escape(error)}</p>` : ""}
    <button type="submit">${icon(16, LOG_IN)}Sign in</button>
  </form>
</main></body></html>`);
}

function readBody(request: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    let body = "";
    request.on("data", (chunk: Buffer) => {
      body += chunk;
      if (body.length > 4096) request.destroy(new Error("body too large"));
    });
    request.on("end", () => resolve(body));
    request.on("error", reject);
  });
}

export function demoAuthPlugin(password: string | undefined): Plugin {
  const cookie = (session: string, maxAge: number) =>
    `${SESSION_COOKIE}=${session}; HttpOnly; SameSite=Strict; Path=/; Max-Age=${maxAge}`;
  const redirect = (response: ServerResponse, location: string) => {
    response.statusCode = 303;
    response.setHeader("Location", location);
    response.end();
  };

  const middleware: Connect.NextHandleFunction = (request, response, next) => {
    const { pathname } = new URL(request.url ?? "/", "http://localhost");
    if (pathname === "/login") {
      if (request.method !== "POST") return loginPage(response, 200);
      void readBody(request)
        .then((body) => {
          const form = new URLSearchParams(body);
          if (!password) return loginPage(response, 401, "IMF_DEMO_PASSWORD is not set in ui/demo/.env.");
          if (!validLogin(password, form.get("username"), form.get("password"))) {
            return loginPage(response, 401, "Wrong username or password.");
          }
          response.setHeader("Set-Cookie", cookie(newSession(), SESSION_HOURS * 3600));
          redirect(response, "/");
        })
        .catch(() => loginPage(response, 400, "Could not read the form."));
      return;
    }
    if (pathname === "/logout") {
      response.setHeader("Set-Cookie", cookie("", 0));
      return redirect(response, "/login");
    }
    if (validSession(request.headers.cookie)) return next();
    if (request.method === "GET" && request.headers.accept?.includes("text/html")) return redirect(response, "/login");
    response.statusCode = 401;
    response.setHeader("Content-Type", "application/json");
    response.end(JSON.stringify({ error: "Sign in first: /login" }));
  };

  return {
    name: "imf-demo-auth",
    // Registered directly (not returned), so it runs before Vite's static files, proxy and the demo routes.
    configureServer: (server) => void server.middlewares.use(middleware),
    configurePreviewServer: (server) => void server.middlewares.use(middleware),
  };
}
