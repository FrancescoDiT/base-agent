"""Behavioural tests for the active input workers and the interactive main."""

import asyncio
import os
import re
import select
import signal
import subprocess
import sys
import threading
import time
import unittest
from collections.abc import Callable

from base_agent.agent.agent import StateMachine
from base_agent.agent.conversation import new_conversation
from base_agent.agent.state import AgentBusyError
from base_agent.bus.bus_message import (
    AnswerGenerated,
    AskAgentCommand,
    BusMessage,
    ErrorMessage,
)
from base_agent.bus.event_bus import EventBus
from base_agent.workers.act.input.keyboard_input_worker import KeyboardInputWorker
from base_agent.workers.active_worker import ActiveWorker
from base_agent.workers.react.llm.model_adapter import ModelWorker
from base_agent.workers.worker import Worker
from tests.fake_openai import FakeOpenAIServer

TIMEOUT = 5.0


def scripted(*lines: str) -> Callable[[str], str]:
    """A read_line that returns the given lines, then raises EOFError like input() on Ctrl-D."""
    it = iter(lines)

    def read_line(prompt: str) -> str:
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    return read_line


class InputTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.bus = EventBus()
        self.seen: list[BusMessage] = []
        self.bus.subscribe(BusMessage, self._record)
        self.bus_task = asyncio.create_task(self.bus.run())

    async def asyncTearDown(self) -> None:
        self.bus_task.cancel()
        await asyncio.gather(self.bus_task, return_exceptions=True)

    async def _record(self, msg: BusMessage) -> None:
        self.seen.append(msg)

    async def settle(self) -> None:
        await asyncio.wait_for(self.bus.join(), TIMEOUT)

    def queries(self) -> list[str]:
        return [m.query for m in self.seen if isinstance(m, AskAgentCommand)]


class ActiveWorkerContractTests(InputTestCase):
    async def test_subclass_without_run_cannot_be_instantiated(self) -> None:
        class NoRun(ActiveWorker):
            pass

        with self.assertRaises(TypeError):
            NoRun(self.bus)  # ty: ignore[abstract-class-instantiation]

    async def test_run_publishes_through_the_stored_bus(self) -> None:
        class Probe(ActiveWorker):
            async def run(self) -> None:
                await self._bus.publish(AskAgentCommand(query="from probe"))

        await asyncio.wait_for(Probe(self.bus).run(), TIMEOUT)
        await self.settle()
        self.assertEqual(self.queries(), ["from probe"])


class KeyboardInputWorkerTests(InputTestCase):
    async def test_is_a_producer_not_a_subscriber(self) -> None:
        bus = EventBus()
        worker = KeyboardInputWorker(bus, read_line=scripted())
        self.assertIsInstance(worker, ActiveWorker)
        self.assertNotIsInstance(worker, Worker)
        self.assertFalse(hasattr(worker, "_handle"))
        self.assertEqual(bus._subscribers, {})

    async def test_each_line_becomes_an_ask_agent_command(self) -> None:
        await asyncio.wait_for(KeyboardInputWorker(self.bus, read_line=scripted("first", "second")).run(), TIMEOUT)
        await self.settle()
        self.assertEqual(self.queries(), ["first", "second"])

    async def test_blank_lines_are_skipped_and_queries_are_stripped(self) -> None:
        await asyncio.wait_for(KeyboardInputWorker(self.bus, read_line=scripted("", "   ", "  ciao  ")).run(), TIMEOUT)
        await self.settle()
        self.assertEqual(self.queries(), ["ciao"])

    async def test_run_returns_on_eof(self) -> None:
        await asyncio.wait_for(KeyboardInputWorker(self.bus, read_line=scripted()).run(), TIMEOUT)
        self.assertEqual(self.queries(), [])

    async def test_a_failing_read_propagates_out_of_run(self) -> None:
        def read_line(prompt: str) -> str:
            raise RuntimeError("tty is gone")

        with self.assertRaisesRegex(RuntimeError, "tty is gone"):
            await asyncio.wait_for(KeyboardInputWorker(self.bus, read_line=read_line).run(), TIMEOUT)

    async def test_a_blocked_read_does_not_block_the_bus(self) -> None:
        release = threading.Event()
        self.addCleanup(release.set)

        def read_line(prompt: str) -> str:
            release.wait(TIMEOUT)
            raise EOFError

        task = asyncio.create_task(KeyboardInputWorker(self.bus, read_line=read_line).run())
        await self.bus.publish(AskAgentCommand(query="from elsewhere"))
        await self.settle()  # dispatched while the reader is still blocked
        self.assertEqual(self.queries(), ["from elsewhere"])
        release.set()
        await asyncio.wait_for(task, TIMEOUT)

    async def test_reader_thread_never_keeps_the_process_alive(self) -> None:
        daemon: list[bool] = []

        def read_line(prompt: str) -> str:
            daemon.append(threading.current_thread().daemon)
            raise EOFError

        await asyncio.wait_for(KeyboardInputWorker(self.bus, read_line=read_line).run(), TIMEOUT)
        self.assertEqual(daemon, [True])

    async def test_cancel_while_blocked_then_late_line_is_dropped(self) -> None:
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def read_line(prompt: str) -> str:
            entered.set()
            release.wait(TIMEOUT)
            return "too late"

        with self.assertNoLogs("asyncio"):
            task = asyncio.create_task(KeyboardInputWorker(self.bus, read_line=read_line).run())
            await asyncio.wait_for(asyncio.to_thread(entered.wait, TIMEOUT), TIMEOUT)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, TIMEOUT)
            release.set()  # the line arrives after the cancellation
            await asyncio.sleep(0.1)
        self.assertEqual(self.queries(), [])


class KeyboardDrivesAgentTests(InputTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.machine = StateMachine(self.bus, new_conversation())
        server = FakeOpenAIServer()
        server.delay = 0.3
        self.addCleanup(server.close)
        client = server.client()
        self.addAsyncCleanup(client.close)
        ModelWorker(self.bus, client)
        await self.machine.start()

    def answers(self) -> list[str]:
        return [m.answer for m in self.seen if isinstance(m, AnswerGenerated)]

    async def test_typed_line_runs_a_turn(self) -> None:
        await asyncio.wait_for(KeyboardInputWorker(self.bus, read_line=scripted("a")).run(), TIMEOUT)
        await self.settle()
        self.assertEqual(self.answers(), ["Echo: a"])
        self.assertEqual(self.machine.state_name, "IDLE")

    async def test_line_typed_while_busy_is_rejected_by_the_machine(self) -> None:
        await asyncio.wait_for(KeyboardInputWorker(self.bus, read_line=scripted("first", "second")).run(), TIMEOUT)
        await self.settle()
        self.assertEqual(self.queries(), ["first", "second"])  # the worker published both
        (busy,) = [m for m in self.seen if isinstance(m, ErrorMessage)]
        self.assertIsInstance(busy.error, AgentBusyError)
        self.assertEqual(self.answers(), ["Echo: first"])
        self.assertEqual(self.machine.state_name, "IDLE")


class InteractiveMainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = FakeOpenAIServer()
        self.addCleanup(self.server.close)

    def spawn(self) -> subprocess.Popen[bytes]:
        proc = subprocess.Popen(
            [sys.executable, "-B", "-m", "base_agent.main"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=os.environ | {"OPENAI_API_KEY": "test-key", "OPENAI_BASE_URL": self.server.base_url},
        )

        def reap() -> None:
            if proc.poll() is None:
                proc.kill()
            proc.communicate()

        self.addCleanup(reap)
        return proc

    def test_piped_input_runs_the_turn_and_exits_on_eof(self) -> None:
        proc = self.spawn()
        out, err = proc.communicate(b"typed on stdin\n", timeout=TIMEOUT)
        self.assertEqual(proc.returncode, 0, err.decode())
        text = out.decode()
        answer = "Echo: typed on stdin"
        self.assertIn(answer, text)  # the typed line, not a hard-coded query, drove the turn
        self.assertLess(text.index(answer), text.index("[MAIN] Final agent state: IDLE"))

    def test_ctrl_c_at_the_prompt_exits_promptly(self) -> None:
        proc = self.spawn()
        assert proc.stdout is not None
        buf = b""
        deadline = time.monotonic() + TIMEOUT
        # wait for the prompt, i.e. the reader is blocked in input(); "-> " is the logger's arrow
        while not re.search(rb"(?<!-)> ", buf):
            remaining = deadline - time.monotonic()
            self.assertGreater(remaining, 0, f"prompt never shown: {buf!r}")
            if select.select([proc.stdout], [], [], remaining)[0]:
                buf += os.read(proc.stdout.fileno(), 4096)
        proc.send_signal(signal.SIGINT)  # stdin stays open: no line will ever arrive
        proc.wait(timeout=TIMEOUT)  # TimeoutExpired = shutdown is waiting for the reader thread


if __name__ == "__main__":
    unittest.main()
