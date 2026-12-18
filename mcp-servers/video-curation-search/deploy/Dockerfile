# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Multi-stage build: compile deps in a full image, run in a slim non-root image.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS builder

WORKDIR /build
COPY requirements.txt .
# requirements.txt is the hashed export of uv.lock: every package is pinned and hash-checked, and none
# is resolved here.
RUN pip install --no-cache-dir --prefix=/install --require-hashes --no-deps -r requirements.txt

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

# Debian's security fixes released since the base image was built: the image scan finds them in the
# current python:3.12-slim. --error-on=any: an update that reaches no mirror fails the build, not upgrades nothing.
RUN apt-get update --error-on=any \
    && DEBIAN_FRONTEND=noninteractive apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -r app --gid 1000 && useradd -r -g app --uid 1000 app

WORKDIR /app
COPY --from=builder /install /usr/local
# Nothing at runtime installs packages: drop pip, which the image scan reports, once it has checked them.
RUN pip check \
    && python -m pip uninstall --yes --no-cache-dir pip
COPY src/ ./src/

ENV PYTHONPATH=/app/src
USER 1000
EXPOSE 8000

CMD ["uvicorn", "search.search_server:app", "--host", "0.0.0.0", "--port", "8000"]
