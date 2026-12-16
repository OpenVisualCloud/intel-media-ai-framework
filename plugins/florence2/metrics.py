# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The Florence-2 server's /metrics, in Prometheus text format, under vLLM's names where they mean the same.

One scraper can then read every engine. Hand-written (no prometheus_client) so the image keeps its dependencies.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
# As in vLLM's HTTP instrumentation, these handlers are not counted in http_requests_total.
EXCLUDED_HANDLERS = frozenset({"/metrics", "/health"})
# Clients can send any method token, so all others share one label to keep the series bounded.
METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"})


def _label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class Metrics:
    """Counters and gauges shared by the event loop (HTTP) and the worker threads (generation)."""

    def __init__(self, model_name: str, handlers: set[str]) -> None:
        self._lock = threading.Lock()
        self._model = _label(model_name)
        self._handlers = handlers
        self._in_flight = 0  # counted handlers, from arrival to response
        self._running = 0  # requests in the chat handler (decoding, or answering without an image)
        self._success = 0
        self._prompt_tokens = 0
        self._generation_tokens = 0
        self._http: dict[tuple[str, str, str], int] = {}

    def counted(self, path: str) -> bool:
        return path not in EXCLUDED_HANDLERS

    def arrived(self) -> None:
        with self._lock:
            self._in_flight += 1

    def responded(self, path: str, method: str, status_code: int) -> None:
        # Unknown paths share one label, as in vLLM, so a scanner cannot grow the series without bound.
        key = (
            path if path in self._handlers else "none",
            method if method in METHODS else "other",
            f"{status_code // 100}xx",
        )
        with self._lock:
            self._in_flight -= 1
            self._http[key] = self._http.get(key, 0) + 1

    @contextmanager
    def running(self) -> Iterator[None]:
        with self._lock:
            self._running += 1
        try:
            yield
        finally:
            with self._lock:
                self._running -= 1

    def succeeded(self, prompt_tokens: int, generation_tokens: int) -> None:
        with self._lock:
            self._success += 1
            self._prompt_tokens += prompt_tokens
            self._generation_tokens += generation_tokens

    def render(self) -> str:
        with self._lock:
            running, waiting = self._running, max(self._in_flight - self._running, 0)
            model = f'model_name="{self._model}"'
            families = [
                ("vllm:num_requests_running", "gauge", "Requests being answered.", [(model, running)]),
                (
                    "vllm:num_requests_waiting",
                    "gauge",
                    "Requests received, not yet answered or running.",
                    [(model, waiting)],
                ),
                (
                    "vllm:request_success_total",
                    "counter",
                    "Requests answered.",
                    [(f'finished_reason="stop",{model}', self._success)],
                ),
                (
                    "vllm:prompt_tokens_total",
                    "counter",
                    "Text prompt tokens (the image's are not counted).",
                    [(model, self._prompt_tokens)],
                ),
                (
                    "vllm:generation_tokens_total",
                    "counter",
                    "Tokens generated (the returned beam).",
                    [(model, self._generation_tokens)],
                ),
                (
                    "http_requests_total",
                    "counter",
                    "HTTP requests by handler, method and status class.",
                    [
                        (f'handler="{_label(h)}",method="{_label(m)}",status="{s}"', n)
                        for (h, m, s), n in sorted(self._http.items())
                    ],
                ),
            ]
        lines = []
        for name, kind, doc, samples in families:
            lines += [f"# HELP {name} {doc}", f"# TYPE {name} {kind}"]
            lines += [f"{name}{{{labels}}} {float(value)}" for labels, value in samples]
        return "\n".join(lines) + "\n"
