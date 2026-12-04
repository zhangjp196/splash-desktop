"""The expert priority profile builder (dev/tools/expert_priority_profile.py):
a route trace becomes the profile --expert-priority reads."""

import json
import tempfile
import unittest
from pathlib import Path

from dev.tools import expert_priority_profile as builder


def event(block, phase, experts, identity="org/model", digest="hash-a", rows=8):
    return json.dumps(
        {
            "v": 2,
            "model_identity": identity,
            "weight_manifest_hash": digest,
            "block": block,
            "phase": phase,
            "rows": rows,
            "experts": list(experts),
        }
    )


class ProfileTests(unittest.TestCase):
    def write(self, *lines):
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(directory, True))
        trace = directory / "trace.jsonl"
        trace.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return trace

    def test_a_block_ranks_its_experts_by_how_often_they_were_routed(self):
        trace = self.write(
            event(0, "prefill", [4, 9]),
            event(0, "prefill", [9]),
            event(0, "decode", [9, 1]),
            event(1, "decode", [7]),
        )
        events, identity = builder.read_trace(trace)
        document = builder.profile(events, identity)
        self.assertEqual(document["schema_version"], builder.SCHEMA_VERSION)
        self.assertEqual(
            (document["model_identity"], document["weight_manifest_hash"]),
            ("org/model", "hash-a"),
        )
        # Block 0's experts sum over the phases: 9 three times, 4 and 1 once.
        prefill, decode, second = document["groups"]
        self.assertEqual(
            [(group["block"], group["phase"]) for group in document["groups"]],
            [(0, "prefill"), (0, "decode"), (1, "decode")],
        )
        self.assertEqual(
            [(entry["expert"], entry["loads"]) for entry in prefill["experts"]],
            [(9, 2), (4, 1)],
        )
        self.assertEqual(
            [(entry["expert"], entry["loads"]) for entry in decode["experts"]],
            [(1, 1), (9, 1)],
        )
        self.assertEqual(
            [(entry["expert"], entry["loads"]) for entry in second["experts"]],
            [(7, 1)],
        )

    def test_an_expert_routed_twice_in_one_load_counts_once(self):
        trace = self.write(event(0, "decode", [3, 3, 3]))
        events, identity = builder.read_trace(trace)
        document = builder.profile(events, identity)
        self.assertEqual(document["groups"][0]["experts"], [{"expert": 3, "loads": 1}])

    def test_a_trace_that_breaks_its_format_is_an_error(self):
        cases = {
            "not json": ["{"],
            "another version": [json.dumps({"v": 1, "model_identity": "m", "weight_manifest_hash": "h"})],
            "no identity": [json.dumps({"v": 2, "block": 0, "phase": "decode", "experts": []})],
            "mixed models": [event(0, "decode", [1]), event(0, "decode", [2], digest="hash-b")],
            "bad phase": [event(0, "training", [1])],
            "bad block": [event(-1, "decode", [1])],
            "bad experts": [event(0, "decode", ["1"])],
        }
        for name, lines in cases.items():
            with self.subTest(name=name):
                trace = self.write(*lines)
                with self.assertRaises(ValueError):
                    builder.read_trace(trace)
        empty = self.write()
        with self.assertRaises(ValueError):
            builder.read_trace(empty)

    def test_the_command_writes_the_profile_the_engine_reads(self):
        trace = self.write(event(2, "prefill", [5, 6]), event(2, "prefill", [6]))
        output = trace.with_name("profile.json")
        self.assertEqual(builder.main([str(trace), "-o", str(output)]), 0)
        document = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(document["model_identity"], "org/model")
        self.assertEqual(document["groups"][0]["block"], 2)
        self.assertEqual(
            [(entry["expert"], entry["loads"]) for entry in document["groups"][0]["experts"]],
            [(6, 2), (5, 1)],
        )

    def test_the_command_refuses_a_top_k_outside_its_range(self):
        trace = self.write(event(0, "decode", [1]))
        output = trace.with_name("profile.json")
        self.assertEqual(builder.main([str(trace), "-o", str(output), "--top-k", "0"]), 1)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
