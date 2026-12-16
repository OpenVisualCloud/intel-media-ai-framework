# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Multi-stage build: compile deps in a full image, run in a slim non-root image.
FROM python:3.12-slim AS builder

WORKDIR /build
COPY requirements.txt .
# requirements.txt is the hashed export of uv.lock: every package is pinned and hash-checked, and none
# is resolved here.
RUN pip install --no-cache-dir --prefix=/install --require-hashes --no-deps -r requirements.txt

FROM python:3.12-slim

RUN groupadd -r app --gid 1000 && useradd -r -g app --uid 1000 app

WORKDIR /app
COPY --from=builder /install /usr/local
RUN pip check
COPY src/ ./src/

ENV PYTHONPATH=/app/src
USER 1000
EXPOSE 8000

CMD ["uvicorn", "search.search_server:app", "--host", "0.0.0.0", "--port", "8000"]
