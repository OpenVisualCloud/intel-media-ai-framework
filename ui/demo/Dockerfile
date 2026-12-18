# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Intel Media AI Framework Demo UI image.
#
# Serves the built UI and the demo's server routes (vite-demo-server.ts) with
# `vite preview`, which also proxies /langflow/* and injects the API key.
# `vite preview` is a development-grade server: publish it on loopback only.

FROM node:22-alpine@sha256:83d923b3c7447fd998cbada9d918d67f64efc7375a104f4ce681f0e8cd496400 AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
RUN npm run build
# The preview server needs no type checker: drop it (typescript ships a compiled Go binary).
RUN rm -rf node_modules/typescript node_modules/@typescript node_modules/@types

FROM node:22-alpine@sha256:83d923b3c7447fd998cbada9d918d67f64efc7375a104f4ce681f0e8cd496400
WORKDIR /app
# Alpine's security fixes released since the base image was built: the image scan finds them in the
# current node:22-alpine. apk fails the build when a repository is unreachable, rather than upgrading nothing.
RUN apk upgrade --no-cache
# Nothing at runtime installs packages: drop the base image's package managers, and what they bring.
RUN rm -rf /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/corepack /opt/yarn-v* \
    /usr/local/bin/npm /usr/local/bin/npx /usr/local/bin/corepack /usr/local/bin/yarn /usr/local/bin/yarnpkg
# Application files stay root-owned and read-only to the runtime user.
# The preview server needs its dependencies (vite, the config's plugins, pg).
COPY --from=build /app/node_modules ./node_modules
COPY --from=build /app/dist ./dist
COPY package.json vite.config.ts vite-demo-auth.ts vite-demo-server.ts tsconfig.json tsconfig.node.json ./
# Vite bundles vite.config.ts into this directory at start-up.
RUN mkdir -p node_modules/.vite-temp && chown node:node node_modules/.vite-temp

USER node
ENV WORKSPACE_DIR=/workspace
EXPOSE 5173
# -Y off: BusyBox wget ignores no_proxy, so a proxy from ~/.docker/config.json would catch this loopback probe.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
  CMD ["sh", "-c", "wget -Y off -q -O /dev/null \"http://127.0.0.1:${DEMO_LISTEN_PORT:-5173}/login\" || exit 1"]

CMD ["sh", "-c", "exec node_modules/.bin/vite preview --host \"${DEMO_LISTEN_HOST:-127.0.0.1}\" --port \"${DEMO_LISTEN_PORT:-5173}\" --strictPort"]
