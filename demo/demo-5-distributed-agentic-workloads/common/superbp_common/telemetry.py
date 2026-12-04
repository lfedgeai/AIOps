"""Optional OpenTelemetry setup.

setup_telemetry(service_name) returns (tracer, meter). Real OTel with OTLP/HTTP export
is used when SUPERBP_OTEL=1 and the otel extra is installed; otherwise no-op objects
are returned so call sites stay uniform. The exporter target is
OTEL_EXPORTER_OTLP_ENDPOINT (default http://127.0.0.1:4318).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


class _NoopSpan:
    def set_attribute(self, key: str, value: Any) -> None: ...
    def set_status(self, *args: Any, **kwargs: Any) -> None: ...
    def record_exception(self, *args: Any, **kwargs: Any) -> None: ...
    def add_event(self, *args: Any, **kwargs: Any) -> None: ...


class _NoopTracer:
    @contextmanager
    def start_as_current_span(self, name: str, **kwargs: Any) -> Iterator[_NoopSpan]:
        yield _NoopSpan()


class _NoopCounter:
    def add(self, amount: float, attributes: dict | None = None) -> None: ...


class _NoopMeter:
    def create_counter(self, name: str, **kwargs: Any) -> _NoopCounter:
        return _NoopCounter()


def setup_telemetry(service_name: str):  # -> tuple[tracer, meter]
    if os.environ.get("SUPERBP_OTEL") == "1":
        try:
            from opentelemetry import metrics as otel_metrics
            from opentelemetry import trace
            from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
                OTLPMetricExporter,
            )
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.metrics import MeterProvider
            from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            endpoint = os.environ.get(
                "OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4318"
            ).rstrip("/")
            resource = Resource.create({"service.name": service_name})

            tracer_provider = TracerProvider(resource=resource)
            tracer_provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces"))
            )
            trace.set_tracer_provider(tracer_provider)

            meter_provider = MeterProvider(
                resource=resource,
                metric_readers=[
                    PeriodicExportingMetricReader(
                        OTLPMetricExporter(endpoint=f"{endpoint}/v1/metrics")
                    )
                ],
            )
            otel_metrics.set_meter_provider(meter_provider)

            return trace.get_tracer(service_name), otel_metrics.get_meter(service_name)
        except Exception:  # noqa: BLE001,S110 — telemetry must never break the service
            pass
    return _NoopTracer(), _NoopMeter()
