"""Context compaction (`--compact-at`): a conversation whose prompt would
leave no room for the reply keeps its newest turns and a note, and the note is
the server's own small request."""

import pathlib
import queue
import unittest
from dataclasses import dataclass

from dev.tests.server_fixtures import (
    FOREVER,
    FakeRuntime,
    HarnessTestCase,
    Plan,
    chat_body,
)
from server import compaction
from server.compaction import NOTE_HEADING


def conversation(turns, last="now?"):
    """A conversation of `turns` user/assistant pairs, then one last user
    turn."""
    messages = [{"role": "system", "content": "You are terse."}]
    for index in range(turns):
        messages.append({"role": "user", "content": f"question {index} alpha beta"})
        messages.append({"role": "assistant", "content": f"answer {index} gamma delta"})
    messages.append({"role": "user", "content": last})
    return messages


class CompactionPolicyTests(unittest.TestCase):
    def test_should_compact_follows_auto_and_a_fraction(self):
        # Off never compacts.
        self.assertFalse(compaction.should_compact(4000, 4096, 8192, 1024, None))
        # Auto compacts when the prompt and the reply would pass the window
        # minus the reserve.
        self.assertTrue(compaction.should_compact(4000, 4096, 8192, 1024, "auto"))
        self.assertFalse(compaction.should_compact(1000, 16, 8192, 1024, "auto"))
        # A fraction compacts once the prompt reaches that share of the window.
        self.assertTrue(compaction.should_compact(4096, 16, 8192, 1024, 0.5))
        self.assertFalse(compaction.should_compact(1024, 16, 8192, 1024, 0.5))

    def test_keep_budget_is_a_quarter_of_the_window_up_to_the_cap(self):
        self.assertEqual(compaction.keep_budget(8192, None), 2048)
        self.assertEqual(compaction.keep_budget(1 << 20, None), 20_000)
        self.assertEqual(compaction.keep_budget(8192, 100), 100)

    def test_a_cut_keeps_the_leading_system_message_and_the_newest_turns(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ]
        # Every message one token: the system message and two turns fit a
        # budget of three.
        self.assertEqual(compaction.choose_cut(messages, len, 3), 2)
        # A budget of one keeps the newest turn alone, the system message
        # beside it.
        self.assertEqual(compaction.choose_cut(messages, len, 1), 3)

    def test_a_cut_never_separates_a_tool_result_from_its_call(self):
        messages = [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b", "tool_calls": [{}]},
            {"role": "tool", "content": "c"},
            {"role": "tool", "content": "d"},
        ]
        # A cut on a tool result moves back to the call it answers.
        self.assertEqual(compaction.adjust_cut(messages, 2), 1)
        self.assertEqual(compaction.adjust_cut(messages, 3), 1)

    def test_the_note_joins_the_leading_system_message(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "old"},
            {"role": "user", "content": "new"},
        ]
        self.assertEqual(
            compaction.compacted_messages(messages, 2, "the note"),
            [
                {"role": "system", "content": f"sys\n\n{NOTE_HEADING}\nthe note"},
                {"role": "user", "content": "new"},
            ],
        )
        # Without one the note becomes the system message.
        self.assertEqual(
            compaction.compacted_messages(
                [{"role": "user", "content": "old"}, {"role": "user", "content": "new"}],
                1,
                "n",
            ),
            [
                {"role": "system", "content": f"{NOTE_HEADING}\nn"},
                {"role": "user", "content": "new"},
            ],
        )

    def test_the_transcript_names_roles_and_tool_calls(self):
        text = compaction.transcript(
            [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": "calling",
                    "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}],
                },
            ]
        )
        self.assertEqual(text, "user: hi\nassistant: calling f({})")


@dataclass
class StubPrompt:
    """A prompt whose rendered size is one token a character."""

    messages: list


class StubRendered:
    def __init__(self, tokens):
        self.tokens = tokens


class StubJob:
    """A job whose generation is already on its event queue."""

    def __init__(self, text, prompt_text):
        self.events = queue.Queue()
        self.events.put(("text", text))
        self.events.put(("done", None))
        self.prompt_text = prompt_text


class StubBackend:
    def __init__(self, note):
        self.note = note
        self.submitted = []

    def submit(self, job):
        self.submitted.append(job)

    def cancel(self, job):
        pass


class StubFrontend:
    """A frontend whose renders and tokenizer count one token a character,
    so a conversation's length decides whether it compacts."""

    def __init__(
        self,
        *,
        context=4096,
        note="the note",
        compact_at="auto",
        compact_keep=None,
        compact_memory=None,
    ):
        self.max_context = context
        self.compact_at = compact_at
        self.compact_keep = compact_keep
        self.compact_memory = compact_memory
        self.backend = StubBackend(note)

    @staticmethod
    def _text(messages):
        return "".join(str(message.get("content") or "") for message in messages)

    def _render_prompt(self, prompt, deadline, cache_salt=0, *, check_context=True):
        text = self._text(prompt.messages)
        self.last_render_text = text
        return StubRendered(list(range(len(text))))

    def _tokenize(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text)))}

    def _generation_job(self, options, tokens, max_new, deadline, flags, **fields):
        assert tokens
        return StubJob(self.backend.note, self.last_render_text)


class CompactionTests(HarnessTestCase):
    def test_a_conversation_that_fits_is_returned_unchanged(self):
        frontend = StubFrontend(context=8192)
        prompt = StubPrompt(conversation(60))
        rendered = frontend._render_prompt(prompt, FOREVER)
        same, out, report = compaction.compact(
            frontend, prompt, rendered, FOREVER, requested=16
        )
        self.assertIs(same, prompt)
        self.assertIs(out, rendered)
        self.assertIsNone(report)
        self.assertEqual(frontend.backend.submitted, [])

    def test_a_conversation_that_would_not_fit_keeps_its_newest_turns_and_a_note(self):
        frontend = StubFrontend(context=4096)
        prompt = StubPrompt(conversation(60))
        rendered = frontend._render_prompt(prompt, FOREVER)
        compacted, out, report = compaction.compact(
            frontend, prompt, rendered, FOREVER, requested=4096
        )
        self.assertIsNotNone(report)
        # The system message carries the note the frontend generated for it.
        self.assertIn(NOTE_HEADING, compacted.messages[0]["content"])
        self.assertIn("You are terse.", compacted.messages[0]["content"])
        self.assertIn("the note", compacted.messages[0]["content"])
        # The newest turn stays word for word, and the oldest is gone.
        self.assertEqual(compacted.messages[-1]["role"], "user")
        self.assertIn("now?", compacted.messages[-1]["content"])
        self.assertNotIn("question 0", str(compacted.messages))
        # The note's own request carried the instruction and the removed turns.
        note_job = frontend.backend.submitted[0]
        note_prompt = note_job.prompt_text
        self.assertIn(compaction.COMPACT_INSTRUCTION, note_prompt)
        self.assertIn("question 0 alpha", note_prompt)
        self.assertGreater(report.removed_messages, 0)
        self.assertGreater(report.prompt_tokens_after, 0)
        self.assertLess(report.prompt_tokens_after, report.prompt_tokens_before)
        self.assertLess(len(out.tokens), len(rendered.tokens))

    def test_compact_keep_decides_how_much_of_the_newest_turns_stays(self):
        frontend = StubFrontend(context=4096, compact_keep=40)
        prompt = StubPrompt(conversation(60))
        rendered = frontend._render_prompt(prompt, FOREVER)
        compacted, out, report = compaction.compact(
            frontend, prompt, rendered, FOREVER, requested=4096
        )
        kept = frontend._text(compacted.messages[1:])
        self.assertLessEqual(len(kept), 40)
        self.assertIn("now?", kept)
        self.assertNotIn("question 59", kept)

    def test_a_conversation_with_one_turn_is_left_alone(self):
        # The most recent user turn is always kept, so a conversation of a
        # system message and one turn has nothing removable.
        frontend = StubFrontend(context=4096, compact_keep=1)
        prompt = StubPrompt(
            [
                {"role": "system", "content": "s" * 2000},
                {"role": "user", "content": "u" * 2000},
            ]
        )
        rendered = frontend._render_prompt(prompt, FOREVER)
        same, out, report = compaction.compact(
            frontend, prompt, rendered, FOREVER, requested=4096
        )
        self.assertIs(same, prompt)
        self.assertIsNone(report)
        self.assertEqual(frontend.backend.submitted, [])

    def test_a_repeated_compaction_reuses_its_note_from_compact_memory(self):
        import tempfile

        directory = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(directory, True))
        prompt = StubPrompt(conversation(60))
        first = StubFrontend(context=4096, compact_memory=pathlib.Path(directory))
        compaction.compact(
            first,
            prompt,
            first._render_prompt(prompt, FOREVER),
            FOREVER,
            requested=4096,
        )
        self.assertEqual(len(first.backend.submitted), 1)
        # The same conversation and the same removed turns need no note again.
        second = StubFrontend(context=4096, compact_memory=pathlib.Path(directory))
        compacted, _, report = compaction.compact(
            second,
            prompt,
            second._render_prompt(prompt, FOREVER),
            FOREVER,
            requested=4096,
        )
        self.assertEqual(second.backend.submitted, [])
        self.assertIn("the note", compacted.messages[0]["content"])
        self.assertEqual(report.note, "the note")

    def test_the_chat_path_compacts_and_sends_its_note_request(self):
        # A share small enough that even these fixtures' two-token prompts
        # compact: the note's request reaches the backend before the answer's,
        # so the wiring through the chat path runs end to end.
        runtime = FakeRuntime(Plan([[4]]), Plan([[4]]))
        harness = self.harness(runtime, compact_at=0.0001)
        body = chat_body(messages=conversation(3), max_tokens=16)
        status, _, payload = harness.request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, payload)
        self.assertEqual(len(runtime.requests), 2)

    def test_the_frontend_refuses_options_it_cannot_run(self):
        runtime = FakeRuntime()
        for options in (
            {"compact_keep": 8},
            {"compact_memory": "/tmp/compaction"},
            {"compact_at": 1.5},
            {"compact_at": 0},
            {"compact_at": "auto", "compact_keep": 0},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.harness(runtime, **options)


if __name__ == "__main__":
    unittest.main()
