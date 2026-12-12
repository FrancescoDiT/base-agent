"""Unit tests of the LoggerWorker: one safe, readable line per bus message."""

import io
import unittest
from dataclasses import dataclass

from base_agent.agent.messages import (
    AnswerGenerated,
    AskAgentCommand,
    CallModelCommand,
    QuerySubmitted,
    StateTransition,
    Trajectory,
)
from base_agent.bus import BusMessage, Command, ErrorMessage, Event
from base_agent.runtime import attach
from base_agent.workers.react.log.logger_worker import LoggerWorker
from tests.support import BusTestCase


@dataclass(frozen=True, slots=True)
class CustomEvent(Event):
    pass


@dataclass(frozen=True, slots=True)
class CustomCommand(Command):
    pass


@dataclass(frozen=True, slots=True)
class CustomMessage(BusMessage):
    pass


def trajectory(**overrides: object) -> Trajectory:
    fields: dict[str, object] = {
        "request_id": "r1",
        "step": 1,
        "model": "gpt-test",
        "sent_messages": 2,
        "latency_s": 0.25,
        "finish_reason": "stop",
        "prompt_tokens": 25,
        "cached_tokens": 0,
        "completion_tokens": 9,
        "cost_usd": 0.0001,
    }
    return Trajectory(**(fields | overrides))  # ty: ignore[invalid-argument-type]


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.render = LoggerWorker().render

    def test_the_renderer_of_the_closest_class_is_chosen(self) -> None:
        error = ErrorMessage(source="src", error=ValueError("bad"), trigger=CallModelCommand, request_id="r1")
        cases = [
            (AskAgentCommand(query="q"), "COMMAND  AskAgent         query='q'"),
            (CallModelCommand(query="q", request_id="r1", messages=()), "COMMAND  CallModel        #r1 query='q'"),
            (QuerySubmitted(query="q", request_id="r1"), "EVENT    QuerySubmitted   #r1 query='q'"),
            (AnswerGenerated(answer="a", request_id="r1"), "EVENT    AnswerGenerated  #r1 answer=a"),
            (StateTransition(from_state=None, to_state="IDLE"), "STATE    (start) -> IDLE"),
            (StateTransition(from_state="IDLE", to_state="REASONING"), "STATE    IDLE -> REASONING"),
            (error, "ERROR    src              #r1 on CallModelCommand: ValueError: bad"),
        ]
        for msg, expected in cases:
            with self.subTest(type(msg).__name__):
                self.assertEqual(self.render(msg), expected)

    def test_an_error_outside_a_turn_has_no_turn_and_may_have_no_trigger(self) -> None:
        self.assertEqual(
            self.render(ErrorMessage(source="src", error=RuntimeError("x"))),
            "ERROR    src              on -: RuntimeError: x",
        )

    def test_the_trajectory_row(self) -> None:
        self.assertEqual(
            self.render(trajectory()),
            "STEP     Trajectory       #r1 step=1 model=gpt-test messages=2 tokens=25(cached 0)->9 "
            "finish=stop cost=0.0001 0.250s",
        )

    def test_the_trajectory_row_without_usage(self) -> None:
        row = self.render(
            trajectory(
                prompt_tokens=None, cached_tokens=None, completion_tokens=None, cost_usd=None, finish_reason=None
            )
        )
        self.assertIn("tokens=-(cached -)->- finish=- cost=- ", row)

    def test_types_without_a_renderer_fall_back_to_the_closest_ancestor(self) -> None:
        self.assertEqual(self.render(CustomEvent()), "EVENT    CustomEvent")
        self.assertEqual(self.render(CustomCommand()), "COMMAND  CustomCommand")
        self.assertTrue(self.render(CustomMessage()).startswith("MSG      CustomMessage    prio="))

    def test_the_answer_is_printed_in_full_with_its_newlines(self) -> None:
        answer = "line one\n" + "x" * 500
        self.assertTrue(self.render(AnswerGenerated(answer=answer, request_id="r1")).endswith(answer))

    def test_short_fields_are_clipped_on_one_line(self) -> None:
        row = self.render(AskAgentCommand(query="a\n  b " + "y" * 200))
        self.assertNotIn("\n", row)
        self.assertIn("query='a b yyy", row)
        self.assertTrue(row.endswith("…'"))


class TerminalSafetyTests(unittest.TestCase):
    """Model output, typed input and error texts are untrusted: they must not drive the terminal."""

    def setUp(self) -> None:
        self.render = LoggerWorker().render

    def test_escape_sequences_are_shown_not_interpreted(self) -> None:
        hostile = "ok\x1b[2J\x1b]0;pwned\x07\r\x9b31m"
        for msg in (
            AnswerGenerated(answer=hostile, request_id="r1"),
            AskAgentCommand(query=hostile),
            ErrorMessage(source=hostile, error=RuntimeError(hostile)),
            trajectory(model=hostile, finish_reason=hostile),
        ):
            with self.subTest(type(msg).__name__):
                row = self.render(msg)
                for raw in ("\x1b", "\x07", "\r", "\x9b"):
                    self.assertNotIn(raw, row)
                self.assertIn("\\x1b[2J", row)

    def test_bidi_overrides_are_shown_not_applied(self) -> None:
        rlo, lri = chr(0x202E), chr(0x2066)  # right-to-left override, left-to-right isolate
        row = self.render(AnswerGenerated(answer=f"abc{rlo}def{lri}", request_id="r1"))
        self.assertNotIn(rlo, row)
        self.assertNotIn(lri, row)
        self.assertIn("abc\\u202edef\\u2066", row)

    def test_ordinary_unicode_and_tabs_are_kept(self) -> None:
        text = "perché è così\tok 🙂"
        self.assertTrue(self.render(AnswerGenerated(answer=text, request_id="r1")).endswith(text))


class PrintTests(BusTestCase):
    async def test_every_bus_message_is_printed_on_a_numbered_line(self) -> None:
        stream = io.StringIO()
        attach(self.bus, LoggerWorker(stream=stream))
        self.run_bus()
        await self.bus.publish(AskAgentCommand(query="q"))  # nobody executes it: an error follows
        await self.settle()
        await self.bus.publish(CustomEvent())
        await self.settle()
        lines = stream.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertRegex(lines[0], r"^  1 \+ *\d+\.\d{3}s  COMMAND  AskAgent")
        self.assertRegex(lines[1], r"^  2 \+ *\d+\.\d{3}s  ERROR    EventBus .*UnroutedCommandError")
        self.assertRegex(lines[2], r"^  3 \+ *\d+\.\d{3}s  EVENT    CustomEvent$")

    def test_the_logger_is_a_reactive_worker_that_publishes_nothing(self) -> None:
        self.assertEqual([topic for topic, _ in LoggerWorker().reactions()], [BusMessage])


if __name__ == "__main__":
    unittest.main()
