"""Integration tests of the whole agent in one process: the composition root (build_agent), the
runtime, the state machine and the real workers, with a scripted person at the keyboard and a
local server in place of the OpenAI API."""

import asyncio
import contextlib
import io
import re
import time
import unittest
from collections.abc import Callable

from base_agent.app import build_agent
from base_agent.runtime import AgentRuntime
from base_agent.settings import Settings
from tests.fake_openai import API_KEY, FakeOpenAIServer
from tests.support import TIMEOUT

SETTINGS = Settings(system_prompt="Be brief.")


def eventually(predicate: Callable[[], bool]) -> None:
    """Block the reader thread until the condition holds, like a person watching the screen."""
    deadline = time.monotonic() + TIMEOUT
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("the screen never showed what the person was waiting for")
        time.sleep(0.005)


class Person:
    """A read_line for the KeyboardInputWorker: each step runs in the reader thread and returns the
    next typed line; when the steps are over the person presses Ctrl-D."""

    def __init__(self, *steps: Callable[[], str]) -> None:
        self._steps = iter(steps)

    def __call__(self, prompt: str) -> str:
        step = next(self._steps, None)
        if step is None:
            raise EOFError
        return step()


class AgentTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.server = FakeOpenAIServer()
        self.addCleanup(self.server.close)
        self.client = self.server.client()
        self.addAsyncCleanup(self.client.close)
        self.screen = io.StringIO()
        self.runtime: AgentRuntime | None = None

    async def run_agent(self, person: Person, settings: Settings = SETTINGS) -> bool:
        self.runtime = build_agent(settings, self.client, read_line=person)
        with contextlib.redirect_stdout(self.screen):
            async with asyncio.timeout(TIMEOUT):
                return await self.runtime.run()

    def shown(self, text: str) -> bool:
        return text in self.screen.getvalue()

    def sent(self, n: int) -> list[str]:
        return [m["content"] for m in self.server.requests[n]["messages"]]


class ChatTests(AgentTestCase):
    async def test_a_typed_line_runs_a_turn_that_finishes_after_ctrl_d(self) -> None:
        # Ctrl-D right after the line: the runtime lets the turn in flight finish before returning
        ok = await self.run_agent(Person(lambda: "ciao"))
        self.assertTrue(ok)
        self.assertEqual(self.sent(0), ["Be brief.", "ciao"])
        self.assertEqual(self.server.authorizations, [f"Bearer {API_KEY}"])
        self.assertTrue(self.shown("answer=Echo: ciao"))
        assert self.runtime is not None
        self.assertEqual(self.runtime.machine.state_name, "IDLE")

    async def test_the_whole_trajectory_is_printed_in_order(self) -> None:
        await self.run_agent(Person(lambda: "ciao"))
        # "  3 +  0.012s  EVENT    QuerySubmitted   #..." -> "EVENT QuerySubmitted #..."
        prefix = re.compile(r"^ *\d+ \+ *\d+\.\d{3}s  ")
        kinds = [" ".join(prefix.sub("", line).split()) for line in self.screen.getvalue().splitlines()]
        expected = [
            "STATE (start)",
            "COMMAND AskAgent",
            "STATE IDLE",
            "EVENT QuerySubmitted",
            "COMMAND CallModel",
            "STEP Trajectory",
            "EVENT AnswerGenerated",
            "STATE REASONING",
        ]
        self.assertEqual([kind[: len(e)] for kind, e in zip(kinds, expected, strict=True)], expected)

    async def test_the_conversation_is_kept_across_typed_lines(self) -> None:
        def after_the_answer() -> str:
            eventually(lambda: self.shown("REASONING -> IDLE"))  # typed once the answer is on screen
            return "come mi chiamo?"

        await self.run_agent(Person(lambda: "mi chiamo Francesco", after_the_answer))
        self.assertEqual(
            self.sent(1), ["Be brief.", "mi chiamo Francesco", "Echo: mi chiamo Francesco", "come mi chiamo?"]
        )

    async def test_a_line_typed_while_the_agent_is_busy_is_rejected(self) -> None:
        def first() -> str:
            self.server.gate.clear()  # the model is slow
            return "first"

        def while_busy() -> str:
            eventually(lambda: len(self.server.requests) == 1)
            return "second"

        def then_quit() -> str:
            eventually(lambda: self.shown("CommandNotAllowedError"))
            self.server.gate.set()
            raise EOFError

        ok = await self.run_agent(Person(first, while_busy, then_quit))
        self.assertTrue(ok)
        self.assertEqual(len(self.server.requests), 1)
        screen = self.screen.getvalue()
        self.assertIn("AskAgentCommand is not allowed in state REASONING", screen)
        self.assertLess(screen.index("CommandNotAllowedError"), screen.index("answer=Echo: first"))


class FailureTests(AgentTestCase):
    async def test_after_a_model_failure_the_next_line_is_answered(self) -> None:
        def first() -> str:
            self.server.status = 500
            return "first"

        def after_the_failure() -> str:
            eventually(lambda: self.shown("REASONING -> IDLE"))
            self.server.status = 200
            return "second"

        ok = await self.run_agent(Person(first, after_the_failure))
        self.assertTrue(ok)
        self.assertTrue(self.shown("ModelCallError: HTTP 500"))
        self.assertTrue(self.shown("answer=Echo: second"))
        self.assertEqual(self.sent(1), ["Be brief.", "second"])  # the failed turn left no trace

    async def test_a_model_that_never_replies_ends_the_turn(self) -> None:
        self.server.gate.clear()
        settings = Settings(call_timeout_s=0.1, turn_timeout_s=0.5)
        ok = await self.run_agent(Person(lambda: "q"), settings)
        self.assertTrue(ok)
        self.assertTrue(self.shown("ModelTimeoutError: no reply within 0.1s"))
        assert self.runtime is not None
        self.assertEqual(self.runtime.machine.state_name, "IDLE")

    async def test_a_broken_keyboard_is_reported_and_run_returns_false(self) -> None:
        def broken() -> str:
            raise OSError("tty is gone")

        ok = await self.run_agent(Person(broken))
        self.assertFalse(ok)
        self.assertTrue(self.shown("KeyboardInputWorker.run"))
        self.assertTrue(self.shown("OSError: tty is gone"))


if __name__ == "__main__":
    unittest.main()
