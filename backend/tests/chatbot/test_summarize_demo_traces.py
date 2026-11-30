"""The demo report counts failed questions once and detects captured text."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from scripts.summarize_demo_traces import summarize


def _trace(*spans: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(data=SimpleNamespace(spans=spans))


def _span(*, inputs=None, outputs=None, attributes=None) -> SimpleNamespace:
    return SimpleNamespace(inputs=inputs, outputs=outputs, attributes=attributes or {})


class DemoTraceSummaryTests(unittest.TestCase):
    def test_counts_failed_questions_once(self) -> None:
        result = summarize([
            _trace(_span(attributes={"failure_code": "provider_error"}),
                   _span(attributes={"failure_code": "provider_error"})),
            _trace(_span()),
        ])
        self.assertEqual(result["traces"], 2)
        self.assertEqual(result["failed_traces"], 1)
        self.assertEqual(result["failure_rate"], 0.5)
        self.assertEqual(result["failure_codes"], {"provider_error": 1})
        self.assertIsNone(result["http_5xx"])

    def test_exposes_content_and_http_failure(self) -> None:
        result = summarize([_trace(_span(
            inputs={"question": "should not be present"},
            attributes={"http_status_code": 503},
        ))])
        self.assertEqual(result["content_spans"], 1)
        self.assertEqual(result["http_5xx"], 1)


if __name__ == "__main__":
    unittest.main()
