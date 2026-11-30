"""Summarize recent demo traces without printing question or answer content."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from datetime import datetime, timedelta, timezone


def summarize(traces: list) -> dict:
    failures: Counter[str] = Counter()
    failed_traces = 0
    content_spans = 0
    http_5xx = 0
    http_status_seen = False
    for trace in traces:
        trace_codes: set[str] = set()
        trace_http_5xx = False
        for span in trace.data.spans:
            if span.inputs not in (None, {}, "") or span.outputs not in (None, {}, ""):
                content_spans += 1
            code = span.attributes.get("failure_code")
            if code:
                trace_codes.add(str(code))
            status = span.attributes.get("http_status_code")
            if isinstance(status, int):
                http_status_seen = True
                trace_http_5xx = trace_http_5xx or status >= 500
        if trace_codes:
            failed_traces += 1
            failures.update(trace_codes)
        http_5xx += trace_http_5xx
    return {
        "traces": len(traces), "content_spans": content_spans,
        "failed_traces": failed_traces,
        "failure_rate": failed_traces / len(traces) if traces else None,
        "failure_codes": dict(sorted(failures.items())),
        "http_5xx": http_5xx if http_status_seen else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()
    if args.days <= 0:
        parser.error("--days must be positive")
    if os.environ.get("LLMOPS_ENVIRONMENT", "").strip().lower() != "demo":
        parser.error("LLMOPS_ENVIRONMENT=demo is required")
    uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if not uri:
        parser.error("MLFLOW_TRACKING_URI is required")

    import mlflow

    mlflow.set_tracking_uri(uri)
    name = os.environ.get("LLMOPS_EXPERIMENT_NAME", "pca-app-development-tracing").strip()
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        print("traces=0 (experiment not found)")
        return 2
    cutoff = int((datetime.now(timezone.utc) - timedelta(days=args.days)).timestamp() * 1000)
    traces = mlflow.search_traces(
        locations=[experiment.experiment_id],
        filter_string=f"timestamp_ms >= {cutoff}",
        return_type="list",
    )
    result = summarize(traces)
    print(f"traces={result['traces']} content_spans={result['content_spans']}")
    print(f"failed_traces={result['failed_traces']} failure_rate={result['failure_rate']}")
    print(f"failure_codes={result['failure_codes']}")
    print(f"http_5xx={result['http_5xx'] if result['http_5xx'] is not None else 'unavailable'}")
    if not traces:
        return 2
    return 1 if result["content_spans"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
