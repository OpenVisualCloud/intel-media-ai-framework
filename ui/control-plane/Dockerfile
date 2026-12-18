# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Intel Media AI Framework Control Plane image.
#
# Serves the built UI and the control plane's serving layer (/config.json,
# /proxy) with `vite preview`, which applies the same allowlist, key
# injection and response trimming as development (vite.proxy.ts).
#
# FLAGGED: `vite preview` is a development-grade server. It is acceptable
# while the control plane is published on loopback only. Before exposing it,
# put the `edge` nginx service in front (compose.yaml) and add TLS and a
# login there. See README.md, "Container", "Not production-ready yet".

FROM node:22-alpine@sha256:83d923b3c7447fd998cbada9d918d67f64efc7375a104f4ce681f0e8cd496400 AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
ARG VITE_APP_BASE_PATH=/
ENV VITE_APP_BASE_PATH=$VITE_APP_BASE_PATH
RUN npm run build
# The preview server needs no type checker or linter: drop them (typescript ships a compiled Go binary).
RUN rm -rf node_modules/typescript node_modules/@typescript node_modules/@types \
    node_modules/oxlint node_modules/@oxlint

FROM node:22-alpine@sha256:83d923b3c7447fd998cbada9d918d67f64efc7375a104f4ce681f0e8cd496400
WORKDIR /app
# Alpine's security fixes released since the base image was built: the image scan finds them in the
# current node:22-alpine. apk fails the build when a repository is unreachable, rather than upgrading nothing.
RUN apk upgrade --no-cache
# Nothing at runtime installs packages: drop the base image's package managers, and what they bring.
RUN rm -rf /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/corepack /opt/yarn-v* \
    /usr/local/bin/npm /usr/local/bin/npx /usr/local/bin/corepack /usr/local/bin/yarn /usr/local/bin/yarnpkg
ARG VITE_APP_BASE_PATH=/
ENV VITE_APP_BASE_PATH=$VITE_APP_BASE_PATH

# Application files stay root-owned and read-only to the runtime user.
# The preview server needs its dependencies (vite and the config's plugins).
COPY --from=build /app/node_modules ./node_modules
COPY --from=build /app/dist ./dist
COPY package.json vite.config.ts vite.proxy.ts config.allowlist.json tsconfig.json tsconfig.node.json ./
# Vite bundles vite.config.ts into this directory at start-up.
RUN mkdir -p node_modules/.vite-temp && chown node:node node_modules/.vite-temp

USER node
EXPOSE 8080
# -Y off: BusyBox wget ignores no_proxy, so a proxy from ~/.docker/config.json would catch this loopback probe.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
  CMD ["sh", "-c", "wget -Y off -q -O /dev/null \"http://127.0.0.1:${IMF_LISTEN_PORT:-8080}${VITE_APP_BASE_PATH%/}/\" || exit 1"]

# IMF_* values are read from the container environment at start-up.
CMD ["sh", "-c", "exec node_modules/.bin/vite preview --host \"${IMF_LISTEN_HOST:-0.0.0.0}\" --port \"${IMF_LISTEN_PORT:-8080}\" --strictPort"]
