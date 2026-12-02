"""Fixed-size latency histograms shared by HTTP preparation and token delivery."""

import math
import threading
import time
from bisect import bisect_left
from contextlib import contextmanager

BUCKETS = (
    0.001,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1,
    2.5,
    5,
    10,
    30,
    60,
    120,
    300,
    900,
    1800,
)
STAGES = (
    "http_request",
    "upload",
    "preparation_queue",
    "preparation",
    "template",
    "tokenization",
    "grammar",
    "images",
    "native_queue",
    "http_ttft",
    "output_interval",
    "sse_write",
)


class LatencyMetrics:
    def __init__(self):
        self._lock = threading.Lock()
        self._counts = {name: [0] * (len(BUCKETS) + 1) for name in STAGES}
        self._sums = dict.fromkeys(STAGES, 0.0)
        self._sse_frames = 0
        self._sse_write_calls = 0
        self._sse_bytes_attempted = 0
        self._sse_failures = 0

    def observe(self, stage, seconds):
        if not math.isfinite(seconds) or seconds < 0:
            return
        with self._lock:
            self._counts[stage][bisect_left(BUCKETS, seconds)] += 1
            self._sums[stage] += seconds

    def observe_sse_write(self, seconds, frame_bytes, *, frames=1, failed=False):
        if (
            not math.isfinite(seconds)
            or seconds < 0
            or frame_bytes < 0
            or isinstance(frames, bool)
            or not isinstance(frames, int)
            or frames < 0
        ):
            return
        with self._lock:
            self._counts["sse_write"][bisect_left(BUCKETS, seconds)] += 1
            self._sums["sse_write"] += seconds
            self._sse_frames += frames
            self._sse_write_calls += 1
            self._sse_bytes_attempted += frame_bytes
            self._sse_failures += bool(failed)

    @contextmanager
    def measure(self, stage):
        started = time.monotonic()
        try:
            yield
        finally:
            self.observe(stage, time.monotonic() - started)

    def snapshot(self):
        with self._lock:
            result = {}
            for stage, counts in self._counts.items():
                cumulative = 0
                buckets = {}
                for bound, count in zip((*BUCKETS, "+Inf"), counts):
                    cumulative += count
                    buckets[str(bound)] = cumulative
                result[stage] = {
                    "buckets": buckets,
                    "count": cumulative,
                    "sum": self._sums[stage],
                }
            result["sse_io"] = {
                "frames": self._sse_frames,
                "write_calls": self._sse_write_calls,
                "bytes_attempted": self._sse_bytes_attempted,
                "failures": self._sse_failures,
            }
            return result


class RequestLatency:
    def __init__(self, metrics, received_at):
        self.metrics = metrics
        self.received_at = received_at
        self.last_output = None
        self.sse_frames = 0
        self.sse_write_calls = 0
        self.sse_bytes_attempted = 0
        self.sse_failures = 0
        self.sse_write_seconds = 0.0
        self.sse_write_max_seconds = 0.0

    def sse_write(self, seconds, frame_bytes, *, frames=1, failed=False):
        self.metrics.observe_sse_write(
            seconds, frame_bytes, frames=frames, failed=failed
        )
        self.sse_frames += frames
        self.sse_write_calls += 1
        self.sse_bytes_attempted += frame_bytes
        self.sse_failures += bool(failed)
        self.sse_write_seconds += seconds
        self.sse_write_max_seconds = max(self.sse_write_max_seconds, seconds)

    def sse_snapshot(self):
        return {
            "sse_write_frames": self.sse_frames,
            "sse_write_calls": self.sse_write_calls,
            "sse_write_bytes_attempted": self.sse_bytes_attempted,
            "sse_write_failures": self.sse_failures,
            "sse_write_ms": self.sse_write_seconds * 1000.0,
            "sse_write_max_ms": self.sse_write_max_seconds * 1000.0,
        }

    def tokens(self):
        # Token callbacks for a request are serialized by the native transport.
        now = time.monotonic()
        if self.last_output is None:
            self.metrics.observe("http_ttft", now - self.received_at)
        else:
            self.metrics.observe("output_interval", now - self.last_output)
        self.last_output = now


def prometheus_latency(snapshot):
    lines = []
    for stage in STAGES:
        values = snapshot.get(stage)
        if values is None:
            continue
        name = f"splash_{stage}_seconds"
        lines.append(f"# TYPE {name} histogram")
        for bound, count in values["buckets"].items():
            lines.append(f'{name}_bucket{{le="{bound}"}} {count}')
        lines.append(f"{name}_count {values['count']}")
        lines.append(f"{name}_sum {values['sum']}")
    sse_io = snapshot.get("sse_io", {})
    for suffix, value in (
        ("frames_total", sse_io.get("frames")),
        ("write_calls_total", sse_io.get("write_calls")),
        ("bytes_attempted_total", sse_io.get("bytes_attempted")),
        ("write_failures_total", sse_io.get("failures")),
    ):
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            lines.append(f"splash_sse_{suffix} {value}")
    return lines
