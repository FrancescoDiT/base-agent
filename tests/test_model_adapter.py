"""Behavioural tests for the OpenAI model adapter (ModelWorker) and the CLI chat."""

import asyncio
import os
import select
import subprocess
import sys
import time
import unittest

from base_agent.agent.agent import StateMachine
from base_agent.agent.conversation import SYSTEM_PROMPT, new_conversation
from base_agent.bus.bus_message import (
    AnswerGenerated,
    AskAgentCommand,
    BusMessage,
    CallModelCommand,
    ErrorMessage,
    Trajectory,
)
from base_agent.bus.event_bus import EventBus
from base_agent.workers.react.llm.model_adapter import MAX_COMPLETION_TOKENS, MODEL, EmptyAnswerError, ModelWorker
from base_agent.workers.react.log.logger_worker import LoggerWorker
from tests.fake_openai import USAGE, FakeOpenAIServer

TIMEOUT = 5.0
SYSTEM = {"role": "system", "content": SYSTEM_PROMPT}


class ModelTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.server = FakeOpenAIServer()
        self.addCleanup(self.server.close)
        self.client = self.server.client()
        self.addAsyncCleanup(self.client.close)
        self.bus = EventBus()
        self.seen: list[BusMessage] = []
        self.bus.subscribe(BusMessage, self._record)
        self.conversation = new_conversation()
        self.machine = StateMachine(self.bus, self.conversation)
        self.model = ModelWorker(self.bus, self.client)
        self.bus_task = asyncio.create_task(self.bus.run())
        await self.machine.start()

    async def asyncTearDown(self) -> None:
        self.bus_task.cancel()
        await asyncio.gather(self.bus_task, return_exceptions=True)

    async def _record(self, msg: BusMessage) -> None:
        self.seen.append(msg)

    async def ask(self, query: str) -> None:
        await self.bus.publish(AskAgentCommand(query=query))
        await asyncio.wait_for(self.bus.join(), TIMEOUT)

    def of[M: BusMessage](self, kind: type[M]) -> list[M]:
        return [m for m in self.seen if isinstance(m, kind)]


class ModelAdapterTests(ModelTestCase):
    async def test_request_follows_the_chat_completions_standard(self) -> None:
        await self.ask("q")
        (body,) = self.server.requests
        self.assertEqual((MODEL, MAX_COMPLETION_TOKENS), ("gpt-4o-mini", 300))
        self.assertEqual(
            body,
            {
                "model": MODEL,
                "messages": [SYSTEM, {"role": "user", "content": "q"}],
                "max_completion_tokens": MAX_COMPLETION_TOKENS,
            },
        )

    async def test_the_second_turn_sends_the_whole_history(self) -> None:
        await self.ask("first")
        await self.ask("second")
        self.assertEqual(
            [m["content"] for m in self.server.requests[1]["messages"]],
            [SYSTEM_PROMPT, "first", "Echo: first", "second"],
        )

    async def test_the_answer_is_the_assistant_content(self) -> None:
        self.server.content = "Il 2006 l'ha vinto l'Italia."
        await self.ask("Chi ha vinto i mondiali 2006?")
        (answer,) = self.of(AnswerGenerated)
        self.assertEqual(answer.answer, "Il 2006 l'ha vinto l'Italia.")
        self.assertEqual(answer.request_id, self.of(CallModelCommand)[0].request_id)
        self.assertEqual(self.conversation["messages"][-1], {"role": "assistant", "content": answer.answer})

    async def test_model_and_limit_are_configurable(self) -> None:
        bus = EventBus()
        ModelWorker(bus, self.client, model="gpt-4.1-nano", max_completion_tokens=50)
        task = asyncio.create_task(bus.run())
        try:
            await bus.publish(CallModelCommand(query="q", request_id="r", messages=({"role": "user", "content": "q"},)))
            await asyncio.wait_for(bus.join(), TIMEOUT)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(self.server.requests[-1]["model"], "gpt-4.1-nano")
        self.assertEqual(self.server.requests[-1]["max_completion_tokens"], 50)

    async def test_an_empty_answer_fails_the_turn(self) -> None:
        for content in ("", "   "):
            with self.subTest(content=content):
                self.server.content = content
                self.seen.clear()
                await self.ask("q")
                (error,) = self.of(ErrorMessage)
                self.assertIsInstance(error.error, EmptyAnswerError)
                self.assertEqual(error.request_id, self.of(CallModelCommand)[0].request_id)
                self.assertEqual(self.of(AnswerGenerated), [])
                self.assertEqual(self.machine.state_name, "IDLE")
        self.assertEqual(self.conversation["messages"], [SYSTEM])


class TrajectoryTests(ModelTestCase):
    async def test_one_trajectory_per_call_with_usage_and_cost(self) -> None:
        self.server.usage = USAGE | {"prompt_tokens_details": {"cached_tokens": 16}}
        self.server.extra = {"cost_usd": 0.0001}
        await self.ask("q")
        (step,) = self.of(Trajectory)
        self.assertEqual(step.request_id, self.of(CallModelCommand)[0].request_id)
        self.assertEqual((step.step, step.model, step.sent_messages), (1, MODEL, 2))
        self.assertEqual((step.prompt_tokens, step.cached_tokens, step.completion_tokens), (25, 16, 9))
        self.assertEqual(step.cost_usd, 0.0001)
        self.assertGreaterEqual(step.latency_s, 0)

    async def test_the_trajectory_precedes_the_answer(self) -> None:
        await self.ask("q")
        order = [type(m).__name__ for m in self.seen]
        self.assertLess(order.index("Trajectory"), order.index("AnswerGenerated"))

    async def test_a_call_with_an_empty_answer_is_still_traced(self) -> None:
        self.server.content = ""
        await self.ask("q")
        self.assertEqual(len(self.of(Trajectory)), 1)
        self.assertIsInstance(self.of(ErrorMessage)[0].error, EmptyAnswerError)

    async def test_missing_usage_and_cost_become_none(self) -> None:
        self.server.usage = None
        await self.ask("q")
        (step,) = self.of(Trajectory)
        self.assertEqual((step.prompt_tokens, step.cached_tokens, step.completion_tokens, step.cost_usd), (None,) * 4)

    async def test_only_the_logger_listens_to_trajectory(self) -> None:
        bus = EventBus()
        StateMachine(bus, new_conversation())
        ModelWorker(bus, self.client)
        logger = LoggerWorker(bus)
        self.assertEqual(bus._handlers_for(Trajectory), (logger._handle,))


class TrajectoryLoggerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.logger = LoggerWorker(EventBus())

    def test_trajectory_row(self) -> None:
        step = Trajectory(
            request_id="r1",
            step=1,
            model="gpt-4o-mini",
            sent_messages=3,
            latency_s=0.4567,
            prompt_tokens=25,
            cached_tokens=16,
            completion_tokens=9,
            cost_usd=0.0001,
        )
        self.assertEqual(
            self.logger._render(step),
            "STEP     Trajectory       #r1 step=1 model=gpt-4o-mini messages=3 "
            "tokens=25(cached 16)->9 cost=0.0001 0.457s",
        )

    def test_trajectory_row_without_usage(self) -> None:
        step = Trajectory(request_id="r1", step=1, model="m", sent_messages=1, latency_s=0.0)
        self.assertIn("tokens=-(cached -)->- cost=-", self.logger._render(step))

    def test_the_answer_is_printed_in_full(self) -> None:
        long = "word " * 40 + "\nsecond line"
        row = self.logger._render(AnswerGenerated(answer=long, request_id="r1"))
        self.assertEqual(row, f"EVENT    AnswerGenerated  #r1 answer={long}")


class CliChatTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = FakeOpenAIServer()
        self.addCleanup(self.server.close)
        # main() builds AsyncOpenAI() from the environment: point it at the fake server.
        # PYTHONUNBUFFERED: on a pipe print() is block-buffered, a terminal flushes every line.
        self.env = os.environ | {
            "OPENAI_API_KEY": "test-key",
            "OPENAI_BASE_URL": self.server.base_url,
            "PYTHONUNBUFFERED": "1",
        }

    def spawn(self, env: dict[str, str]) -> subprocess.Popen[bytes]:
        proc = subprocess.Popen(
            [sys.executable, "-B", "-m", "base_agent.main"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )

        def reap() -> None:
            if proc.poll() is None:
                proc.kill()
            proc.communicate()

        self.addCleanup(reap)
        return proc

    def read_until(self, proc: subprocess.Popen[bytes], marker: bytes, buf: bytes = b"") -> bytes:
        assert proc.stdout is not None
        deadline = time.monotonic() + TIMEOUT
        while marker not in buf:
            remaining = deadline - time.monotonic()
            self.assertGreater(remaining, 0, f"{marker!r} never shown: {buf!r}")
            if select.select([proc.stdout], [], [], remaining)[0]:
                buf += os.read(proc.stdout.fileno(), 4096)
        return buf

    def test_the_conversation_is_kept_across_typed_lines(self) -> None:
        proc = self.spawn(self.env)
        assert proc.stdin is not None
        proc.stdin.write(b"mi chiamo Francesco\n")
        proc.stdin.flush()
        # like a person: the next line is typed only once the answer is on screen
        buf = self.read_until(proc, b"Echo: mi chiamo Francesco")
        proc.stdin.write(b"come mi chiamo?\n")
        proc.stdin.close()
        buf = self.read_until(proc, b"[MAIN] Final agent state: IDLE", buf)
        self.assertEqual(proc.wait(TIMEOUT), 0)
        self.assertEqual(
            [m["content"] for m in self.server.requests[1]["messages"]],
            [SYSTEM_PROMPT, "mi chiamo Francesco", "Echo: mi chiamo Francesco", "come mi chiamo?"],
        )

    def test_a_missing_api_key_fails_before_the_prompt(self) -> None:
        env = {k: v for k, v in os.environ.items() if not k.startswith("OPENAI_")}
        proc = self.spawn(env)
        out, err = proc.communicate(b"ciao\n", timeout=TIMEOUT)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("OPENAI_API_KEY", err.decode())
        self.assertNotIn(b"> ", out)
        self.assertEqual(self.server.requests, [])


if __name__ == "__main__":
    unittest.main()
