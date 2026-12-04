"""POST /v1/thermal over HTTP: a duty the engine's pacer can honor changes the
running engine's prefill duty, and the answer says the duty it holds."""

import http.client
import json
import unittest
from unittest import mock

from dev.tests.server_fixtures import THROTTLE, FakeRuntime, HarnessTestCase
from server import runtime as engine_runtime


class ThermalTests(HarnessTestCase):
    def post(self, harness, body, headers=None):
        """A POST of this JSON body, and its status and answer."""
        connection = http.client.HTTPConnection(
            *harness.server.server_address, timeout=3
        )
        self.addCleanup(connection.close)
        data = json.dumps(body).encode()
        connection.putrequest("POST", "/v1/thermal")
        for name, value in {
            "Content-Type": "application/json",
            "Content-Length": str(len(data)),
            **(headers or {}),
        }.items():
            connection.putheader(name, value)
        connection.endheaders(data)
        response = connection.getresponse()
        return response.status, json.loads(response.read())

    def test_a_duty_in_range_reaches_the_engine_and_the_answer_says_what_it_holds(
        self,
    ):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        status, payload = self.post(harness, {"prefill_duty_percent": 55})
        self.assertEqual(status, 200)
        self.assertEqual(runtime.thermal_calls, [55.0])
        self.assertEqual(payload["prefill_duty_percent"], 55.0)
        self.assertEqual(payload["throttle"], THROTTLE)

    def test_the_engine_answers_the_duty_it_holds_rather_than_the_one_asked_for(
        self,
    ):
        runtime = FakeRuntime()
        runtime.thermal_event = FakeRuntime().thermal_event
        harness = self.harness(runtime)
        status, payload = self.post(harness, {"prefill_duty_percent": 10})
        self.assertEqual((status, payload["prefill_duty_percent"]), (200, 55.0))
        self.assertEqual(runtime.thermal_calls, [10.0])

    def test_a_duty_out_of_range_or_not_a_number_is_refused_before_the_engine(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        for body in (
            {"prefill_duty_percent": 5},
            {"prefill_duty_percent": 101},
            {"prefill_duty_percent": "55"},
            {"prefill_duty_percent": True},
            {"prefill_duty_percent": None},
            {},
            {"prefill_duty_percent": 55, "thermal_scale": 0.5},
        ):
            with self.subTest(body=body):
                status, payload = self.post(harness, body)
                self.assertEqual(status, 400)
                self.assertEqual(payload["error"]["code"], "invalid_request_error")
        self.assertEqual(runtime.thermal_calls, [])

    def test_an_engine_that_does_not_answer_or_fails_is_unavailable(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        for error, code in (
            (TimeoutError("native status response timed out"), "engine_busy"),
            (
                engine_runtime.EngineUnhealthy("native loop failed"),
                "runtime_unavailable",
            ),
        ):
            with self.subTest(code=code):
                with mock.patch.object(runtime, "set_prefill_duty", side_effect=error):
                    status, payload = self.post(harness, {"prefill_duty_percent": 55})
                self.assertEqual((status, payload["error"]["code"]), (503, code))

    def test_the_change_needs_the_api_key(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime, api_key="test-server-key")
        self.assertEqual(self.post(harness, {"prefill_duty_percent": 55})[0], 401)
        self.assertEqual(
            self.post(
                harness,
                {"prefill_duty_percent": 55},
                {"Authorization": "Bearer test-server-key"},
            )[0],
            200,
        )
        self.assertEqual(runtime.thermal_calls, [55.0])


if __name__ == "__main__":
    unittest.main()
