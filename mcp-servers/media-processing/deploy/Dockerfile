# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

FROM intel/dlstreamer@sha256:2380ef0ae8564e63e07bb8764d198bddee0f872ac675f52f158989a1087b34cb

USER root
WORKDIR /app

COPY pyproject.toml requirements-deploy.txt README.md LICENSE THIRD-PARTY-PROGRAMS ./
COPY src/ ./src/
COPY models/ ./models/
COPY tests/ ./tests/
COPY scripts/audit_python_environment.py ./scripts/audit_python_environment.py
COPY .wheels/ /wheels/

RUN python3 -m venv /opt/media-mcp-venv \
    && venv_site_packages=$(/opt/media-mcp-venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') \
    && ln -s /usr/local/lib/python3.12/dist-packages/gi "${venv_site_packages}/gi" \
    && /opt/media-mcp-venv/bin/python -m pip install \
        --no-cache-dir --no-index --find-links=/wheels --require-hashes \
        --no-deps --requirement requirements-deploy.txt \
    && /opt/media-mcp-venv/bin/python scripts/audit_python_environment.py \
        --requirements requirements-deploy.txt

ENV PATH="/opt/media-mcp-venv/bin:${PATH}" \
    PYTHONPATH="/app/src:/opt/intel/dlstreamer/gstreamer/lib/python3/dist-packages:/opt/intel/dlstreamer/python"

# At most 16 glibc malloc arenas, where the default is eight per core: each of the few hundred
# inference threads would otherwise keep an arena of its own. Seen when alternating
# `track_objects` and `run_frame_ocr`: RSS rose with every new thread, while capped it stayed flat with
# `track_objects` no slower. Too few arenas make the OCR call markedly slower.
ENV MALLOC_ARENA_MAX=16

USER dlstreamer

# The server, so a caller that wants it need not restate it. Every other entry point this image is
# run with — the containerised test layers, the environment audit, an example composition root —
# passes its own command and overrides this.
CMD ["python", "-m", "media_mcp"]
