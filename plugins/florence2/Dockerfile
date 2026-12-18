# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Florence-2 has no native vLLM/OVMS servable (custom encoder-decoder
# architecture, task-prompt based I/O), so it's served with a small
# Transformers + FastAPI wrapper instead of the shared model-serving images.
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

# Debian's security fixes released since the base image was built: the image scan finds them in the
# current python:3.11-slim. --error-on=any: an update that reaches no mirror fails the build, not upgrades nothing.
RUN apt-get update --error-on=any \
    && DEBIAN_FRONTEND=noninteractive apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -r florence2 --gid=5000 && \
    useradd -r -g florence2 --uid=5000 --create-home florence2

WORKDIR /app

COPY requirements.txt .
# Nothing at runtime installs packages: drop pip, which the image scan reports, once it has installed them.
RUN pip install --no-cache-dir --require-hashes -r requirements.txt \
    && python -m pip uninstall --yes --no-cache-dir pip

COPY app.py images.py metrics.py pool.py ./

RUN mkdir -p /cache/huggingface && chown -R florence2:florence2 /app /cache/huggingface

USER florence2

ENV HF_HOME=/cache/huggingface \
    PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
