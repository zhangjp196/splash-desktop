import concurrent.futures
import io
import json
import math
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from dev.tests.server_fixtures import FakeRuntime, HarnessTestCase, Plan, chat_body
from server.chat_format import QWEN
from server.http_handler import FrontendHandler
from server.job import JobEventQueue, NativeResult
from server.latency import BUCKETS, LatencyMetrics, RequestLatency, prometheus_latency
from server.metrics import prometheus_metrics


class LatencyTests(HarnessTestCase):
    def test_scheduler_metric_preserves_zero_and_missing_status(self):
        name = "splash_scheduler_decode_batches_total"
        self.assertIn(
            name + " 0",
            prometheus_metrics({"scheduler": {"decode_batches": 0}}).splitlines(),
        )
        self.assertNotIn(name, prometheus_metrics({"scheduler": {}}))

    def test_buckets_boundaries_and_invalid_samples(self):
        metrics = LatencyMetrics()
        for duration in (0, 0.001, 0.002, 1801, -1, math.inf, math.nan):
            metrics.observe("http_ttft", duration)
        sample = metrics.snapshot()["http_ttft"]
        self.assertEqual(sample["count"], 4)
        self.assertEqual(list(sample["buckets"].values())[:2], [2, 3])
        self.assertEqual(sample["buckets"]["+Inf"], 4)
        text = prometheus_metrics({"latency": metrics.snapshot()})
        self.assertIn('splash_http_ttft_seconds_bucket{le="0.001"} 2', text)
        self.assertIn('splash_http_ttft_seconds_bucket{le="+Inf"} 4', text)
        self.assertIn("splash_http_ttft_seconds_count 4", text)
        self.assertEqual(len(sample["buckets"]), len(BUCKETS) + 1)

    def test_timer_records_failures_and_native_batches_are_not_individual_tokens(self):
        metrics = LatencyMetrics()
        with mock.patch(
            "server.latency.time.monotonic", side_effect=[10, 11, 15, 15.5, 16.5]
        ):
            with self.assertRaises(ValueError):
                with metrics.measure("template"):
                    raise ValueError("bad template")
            request = RequestLatency(metrics, received_at=9)
            request.tokens()
            request.tokens()
            request.tokens()
        snapshot = metrics.snapshot()
        self.assertEqual(snapshot["template"]["sum"], 1)
        self.assertEqual(snapshot["http_ttft"]["sum"], 6)
        self.assertEqual(snapshot["http_ttft"]["count"], 1)
        self.assertEqual(snapshot["output_interval"]["sum"], 1.5)
        self.assertEqual(snapshot["output_interval"]["count"], 2)

    def test_sse_write_histogram_counters_and_request_snapshot(self):
        metrics = LatencyMetrics()
        request = RequestLatency(metrics, received_at=0)
        request.sse_write(0.004, 12)
        request.sse_write(0.002, 5, failed=True)

        snapshot = metrics.snapshot()
        self.assertEqual(snapshot["sse_write"]["count"], 2)
        self.assertAlmostEqual(snapshot["sse_write"]["sum"], 0.006)
        self.assertEqual(
            snapshot["sse_io"],
            {"frames": 2, "write_calls": 2, "bytes_attempted": 17, "failures": 1},
        )
        request_snapshot = request.sse_snapshot()
        self.assertEqual(request_snapshot["sse_write_frames"], 2)
        self.assertEqual(request_snapshot["sse_write_calls"], 2)
        self.assertEqual(request_snapshot["sse_write_bytes_attempted"], 17)
        self.assertEqual(request_snapshot["sse_write_failures"], 1)
        self.assertAlmostEqual(request_snapshot["sse_write_ms"], 6.0)
        self.assertAlmostEqual(request_snapshot["sse_write_max_ms"], 4.0)
        rendered = prometheus_latency(snapshot)
        self.assertIn("splash_sse_write_seconds_count 2", rendered)
        self.assertIn("splash_sse_frames_total 2", rendered)
        self.assertIn("splash_sse_write_calls_total 2", rendered)
        self.assertIn("splash_sse_bytes_attempted_total 17", rendered)
        self.assertIn("splash_sse_write_failures_total 1", rendered)

    def test_sse_batch_writer_coalesces_frames_in_one_flush(self):
        metrics = LatencyMetrics()
        request = RequestLatency(metrics, received_at=0)
        handler = FrontendHandler.__new__(FrontendHandler)
        handler.wfile = io.BytesIO()
        handler._active_sse_latency = request
        handler._sse_batching = True
        handler._sse_buffer = bytearray()
        handler._sse_buffer_frames = 0
        frames = (b"data: {\"x\":1}\n\n", b"event: done\ndata: {}\n\n")

        for frame in frames:
            handler._write_sse(frame)
        self.assertEqual(handler.wfile.getvalue(), b"")
        handler._sse_batching = False
        handler._flush_sse_buffer()

        self.assertEqual(handler.wfile.getvalue(), b"".join(frames))
        self.assertEqual(request.sse_frames, 2)
        self.assertEqual(request.sse_write_calls, 1)
        self.assertEqual(metrics.snapshot()["sse_write"]["count"], 1)
        self.assertEqual(metrics.snapshot()["sse_io"]["frames"], 2)

    def test_sse_batch_writer_flushes_before_exceeding_byte_limit(self):
        metrics = LatencyMetrics()
        request = RequestLatency(metrics, received_at=0)
        handler = FrontendHandler.__new__(FrontendHandler)
        handler.wfile = io.BytesIO()
        handler._active_sse_latency = request
        handler._sse_batching = True
        handler._sse_buffer = bytearray()
        handler._sse_buffer_frames = 0
        frames = (b"a" * 10, b"b" * 10, b"c" * 17)

        with mock.patch("server.http_handler.SSE_BATCH_MAX_BYTES", 16):
            for frame in frames:
                handler._write_sse(frame)
            self.assertEqual(handler.wfile.getvalue(), b"a" * 10 + b"b" * 10 + b"c" * 17)
            self.assertEqual(handler._sse_buffer, b"")

        self.assertEqual(request.sse_frames, 3)
        self.assertEqual(request.sse_write_calls, 3)
        self.assertEqual(metrics.snapshot()["sse_io"]["bytes_attempted"], 37)

    def test_collect_coalesces_text_events_already_queued(self):
        metrics = LatencyMetrics()
        request_latency = RequestLatency(metrics, received_at=time.monotonic())
        events = JobEventQueue()
        events.put(("text", "one"))
        events.put(("text", " two"))
        events.put(("done", NativeResult("stop", 1, 2, 1, 1, 1)))
        job = SimpleNamespace(
            thinking=False,
            may_call_tools=False,
            chat_format=QWEN,
            tool_policy=None,
            reasoning=None,
            public_id="test",
            response_validator=None,
            deadline=time.monotonic() + 10,
            events=events,
        )
        handler = FrontendHandler.__new__(FrontendHandler)
        handler.wfile = io.BytesIO()
        handler._client_disconnected = lambda: False
        handler._last_sse_write = time.monotonic()
        handler._active_sse_latency = request_latency
        handler._sse_batching = False
        handler._sse_buffer = bytearray()
        handler._sse_buffer_frames = 0

        collected = handler._collect(
            job,
            on_text=lambda field, text: handler._sse({field: text}),
            on_tool_delta=lambda _delta: None,
        )

        self.assertEqual(collected.content, "one two")
        self.assertEqual(handler.wfile.getvalue().count(b"\n\n"), 2)
        self.assertEqual(request_latency.sse_frames, 2)
        self.assertEqual(request_latency.sse_write_calls, 1)
        self.assertEqual(
            collected.result.metrics["http_stream"]["sse_write_calls"], 1
        )

    def test_job_event_queue_tracks_text_and_event_high_water_marks(self):
        events = JobEventQueue()
        events.put(("text", "ab"))
        events.put(("start", None))
        events.put(("text", "xyz"))
        self.assertEqual(
            events.output_snapshot(),
            {"event_queue_peak_events": 3, "event_queue_peak_text_chars": 5},
        )
        self.assertEqual(events.get(), ("text", "ab"))
        self.assertEqual(events.get(), ("start", None))
        self.assertEqual(events.get(), ("text", "xyz"))
        self.assertEqual(
            events.output_snapshot(),
            {"event_queue_peak_events": 3, "event_queue_peak_text_chars": 5},
        )

    def test_parallel_recording_and_snapshot_ownership(self):
        metrics = LatencyMetrics()

        def worker(_):
            for _ in range(1000):
                metrics.observe("tokenization", 0.01)

        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, range(4)))
        snapshot = metrics.snapshot()
        self.assertEqual(snapshot["tokenization"]["count"], 4000)
        snapshot["tokenization"]["buckets"].clear()
        self.assertEqual(metrics.snapshot()["tokenization"]["count"], 4000)
        self.assertTrue(prometheus_latency(metrics.snapshot()))

    def test_stream_response_reports_http_write_and_queue_metrics(self):
        harness = self.harness(FakeRuntime(Plan([[14, 15], [14, 15, 4]])))
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(
                stream=True,
                stream_options={"include_usage": True},
                reasoning_effort="none",
            ),
        )
        self.assertEqual(status, 200, payload)
        chunks = [
            json.loads(line[6:])
            for line in payload.decode().splitlines()
            if line.startswith("data: {")
        ]
        final = next(chunk for chunk in chunks if "usage" in chunk)
        stream = final["metrics"]["http_stream"]
        self.assertGreater(stream["sse_write_frames"], 0)
        self.assertLessEqual(stream["sse_write_calls"], stream["sse_write_frames"])
        self.assertGreater(stream["sse_write_bytes_attempted"], 0)
        self.assertGreater(stream["event_queue_peak_events"], 0)
        self.assertGreaterEqual(stream["event_queue_peak_text_chars"], 0)
        status_snapshot = harness.app.latencies.snapshot()
        # The per-request snapshot is attached before the dialect writes its
        # terminal usage/finish frames; the global counters include those too.
        self.assertGreaterEqual(
            status_snapshot["sse_io"]["frames"], stream["sse_write_frames"]
        )
        self.assertGreaterEqual(
            status_snapshot["sse_io"]["write_calls"], stream["sse_write_calls"]
        )
        self.assertGreaterEqual(
            status_snapshot["sse_io"]["bytes_attempted"],
            stream["sse_write_bytes_attempted"],
        )
        metrics_status, _, metrics_payload = harness.request("GET", "/metrics")
        self.assertEqual(metrics_status, 200, metrics_payload)
        self.assertIn(b"splash_sse_write_seconds_count", metrics_payload)
        self.assertIn(b"splash_sse_frames_total", metrics_payload)
        self.assertIn(b"splash_sse_write_calls_total", metrics_payload)
        self.assertIn(b"splash_sse_bytes_attempted_total", metrics_payload)

    def test_latency_histograms_cover_http_preparation_and_token_batches(self):
        harness = self.harness(FakeRuntime(Plan([[4, 4], [4]], delay=0.01)))
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(reasoning_effort="none")
        )
        self.assertEqual(status, 200, payload)
        # The response may arrive just before the handler records its final timer.
        until = time.monotonic() + 1
        while time.monotonic() < until:
            snapshot = harness.app.latencies.snapshot()
            if snapshot["http_request"]["count"]:
                break
            time.sleep(0.001)
        for stage in (
            "http_request",
            "upload",
            "preparation_queue",
            "preparation",
            "template",
            "tokenization",
            "images",
            "http_ttft",
            "output_interval",
        ):
            with self.subTest(stage=stage):
                self.assertEqual(snapshot[stage]["count"], 1)
                self.assertGreater(snapshot[stage]["sum"], 0)
        self.assertGreater(
            snapshot["http_request"]["sum"], snapshot["http_ttft"]["sum"]
        )
        status, _, payload = harness.request("GET", "/metrics")
        self.assertEqual(status, 200, payload)
        self.assertIn(b"splash_http_ttft_seconds_count 1", payload)
        self.assertIn(b"splash_output_interval_seconds_count 1", payload)


if __name__ == "__main__":
    unittest.main()
