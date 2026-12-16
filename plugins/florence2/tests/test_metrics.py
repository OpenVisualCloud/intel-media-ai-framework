# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The /metrics text: vLLM's names and labels, and the request account it closes.

Standard library only (the server's own dependencies are not needed):
python3 -m unittest discover -s plugins/florence2/tests -t plugins/florence2
"""

from __future__ import annotations

import re
import unittest

from metrics import Metrics

MODEL = 'model_name="microsoft/Florence-2-base"'
SAMPLE = re.compile(r'^[a-z_:]+\{([a-z_]+="[^"]*",?)+\} \d+\.\d+$')


def samples(text: str) -> dict[str, float]:
    """Each sample line of the text, by name and labels."""
    out = {}
    for line in text.splitlines():
        if not line.startswith("#"):
            key, _, value = line.rpartition(" ")
            out[key] = float(value)
    return out


class MetricsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.metrics = Metrics("microsoft/Florence-2-base", handlers={"/v1/chat/completions"})

    def test_starts_at_zero_with_every_family_declared(self) -> None:
        text = self.metrics.render()
        self.assertEqual(
            samples(text),
            {
                f"vllm:num_requests_running{{{MODEL}}}": 0,
                f"vllm:num_requests_waiting{{{MODEL}}}": 0,
                f'vllm:request_success_total{{finished_reason="stop",{MODEL}}}': 0,
                f"vllm:prompt_tokens_total{{{MODEL}}}": 0,
                f"vllm:generation_tokens_total{{{MODEL}}}": 0,
            },
        )
        self.assertIn("# TYPE http_requests_total counter", text)
        self.assertTrue(text.endswith("\n"))

    def test_a_request_moves_from_waiting_to_running_to_success(self) -> None:
        self.metrics.arrived()
        self.assertEqual(samples(self.metrics.render())[f"vllm:num_requests_waiting{{{MODEL}}}"], 1)
        with self.metrics.running():
            during = samples(self.metrics.render())
        self.metrics.succeeded(prompt_tokens=7, generation_tokens=40)
        self.metrics.responded("/v1/chat/completions", "POST", 200)
        after = samples(self.metrics.render())

        self.assertEqual(during[f"vllm:num_requests_running{{{MODEL}}}"], 1)
        self.assertEqual(during[f"vllm:num_requests_waiting{{{MODEL}}}"], 0)
        self.assertEqual(after[f"vllm:num_requests_running{{{MODEL}}}"], 0)
        self.assertEqual(after[f"vllm:num_requests_waiting{{{MODEL}}}"], 0)
        self.assertEqual(after[f'vllm:request_success_total{{finished_reason="stop",{MODEL}}}'], 1)
        self.assertEqual(after[f"vllm:prompt_tokens_total{{{MODEL}}}"], 7)
        self.assertEqual(after[f"vllm:generation_tokens_total{{{MODEL}}}"], 40)
        self.assertEqual(after['http_requests_total{handler="/v1/chat/completions",method="POST",status="2xx"}'], 1)

    def test_failures_are_counted_by_status_and_close_the_account(self) -> None:
        self.metrics.arrived()
        with self.assertRaises(RuntimeError), self.metrics.running():
            raise RuntimeError("decode failed")
        self.metrics.responded("/v1/chat/completions", "POST", 500)
        self.metrics.arrived()  # rejected before the handler, e.g. a malformed body
        self.metrics.responded("/v1/chat/completions", "POST", 422)
        self.metrics.arrived()
        self.metrics.responded("/wp-login.php", "GET", 404)
        after = samples(self.metrics.render())

        self.assertEqual(after[f"vllm:num_requests_running{{{MODEL}}}"], 0)
        self.assertEqual(after[f"vllm:num_requests_waiting{{{MODEL}}}"], 0)
        self.assertEqual(after[f'vllm:request_success_total{{finished_reason="stop",{MODEL}}}'], 0)
        self.assertEqual(after['http_requests_total{handler="/v1/chat/completions",method="POST",status="5xx"}'], 1)
        self.assertEqual(after['http_requests_total{handler="/v1/chat/completions",method="POST",status="4xx"}'], 1)
        self.assertEqual(after['http_requests_total{handler="none",method="GET",status="4xx"}'], 1)

    def test_health_and_metrics_are_not_counted(self) -> None:
        self.assertFalse(self.metrics.counted("/metrics"))
        self.assertFalse(self.metrics.counted("/health"))
        self.assertTrue(self.metrics.counted("/v1/chat/completions"))

    def test_every_line_is_prometheus_text(self) -> None:
        self.metrics.arrived()
        self.metrics.responded("/v1/chat/completions", "POST", 200)
        for line in self.metrics.render().splitlines():
            if line.startswith("#"):
                self.assertRegex(line, r"^# (HELP [a-z_:]+ .+|TYPE [a-z_:]+ (counter|gauge))$")
            else:
                self.assertRegex(line, SAMPLE)

    def test_label_values_are_escaped(self) -> None:
        text = Metrics('a"b\\c', handlers=set()).render()
        self.assertIn('model_name="a\\"b\\\\c"', text)

    def test_unsupported_http_methods_share_one_label(self) -> None:
        for i in range(50):
            self.metrics.arrived()
            self.metrics.responded("/v1/chat/completions", f"X-ODD-{i}", 405)
        self.metrics.arrived()
        self.metrics.responded("/v1/chat/completions", "GET", 405)
        found = [k for k in samples(self.metrics.render()) if k.startswith("http_requests_total")]
        self.assertEqual(len(found), 2)
        self.assertEqual(
            samples(self.metrics.render())[
                'http_requests_total{handler="/v1/chat/completions",method="other",status="4xx"}'
            ],
            50.0,
        )


if __name__ == "__main__":
    unittest.main()
