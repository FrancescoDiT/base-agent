"""Unit tests of the KeyboardInputWorker, the active worker that turns typed lines into requests."""

import asyncio
import inspect
import threading
import unittest

from base_agent.agent.messages import AskAgentCommand
from base_agent.bus import EventBus, Outbox
from base_agent.workers import ActiveWorker, ReactiveWorker
from base_agent.workers.act.input.keyboard_input_worker import PROMPT, KeyboardInputWorker
from tests.support import TIMEOUT, BusTestCase, scripted


class KeyboardTestCase(BusTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.run_bus()
        self.out = Outbox(self.bus, allowed=KeyboardInputWorker.publishes, owner="keyboard")

    async def run_worker(self, worker: KeyboardInputWorker) -> None:
        await asyncio.wait_for(worker.run(self.out), TIMEOUT)
        await self.settle()

    def queries(self) -> list[str]:
        return [m.query for m in self.of(AskAgentCommand)]


class KeyboardInputWorkerTests(KeyboardTestCase):
    def test_it_is_an_active_worker_that_never_receives_the_bus(self) -> None:
        self.assertTrue(issubclass(KeyboardInputWorker, ActiveWorker))
        self.assertFalse(issubclass(KeyboardInputWorker, ReactiveWorker))
        self.assertNotIn("bus", inspect.signature(KeyboardInputWorker).parameters)

    async def test_each_line_becomes_an_ask_agent_command(self) -> None:
        await self.run_worker(KeyboardInputWorker(read_line=scripted("first", "second")))
        self.assertEqual(self.queries(), ["first", "second"])

    async def test_blank_lines_are_skipped_and_queries_are_stripped(self) -> None:
        await self.run_worker(KeyboardInputWorker(read_line=scripted("", "   ", "  ciao  ")))
        self.assertEqual(self.queries(), ["ciao"])

    async def test_run_returns_on_eof(self) -> None:
        await self.run_worker(KeyboardInputWorker(read_line=scripted()))
        self.assertEqual(self.queries(), [])

    async def test_the_prompt_is_passed_to_the_reader(self) -> None:
        prompts: list[str] = []

        def read_line(prompt: str) -> str:
            prompts.append(prompt)
            raise EOFError

        await self.run_worker(KeyboardInputWorker(read_line=read_line))
        await self.run_worker(KeyboardInputWorker(read_line=read_line, prompt="? "))
        self.assertEqual(prompts, [PROMPT, "? "])

    async def test_a_failing_read_propagates_out_of_run(self) -> None:
        def read_line(prompt: str) -> str:
            raise RuntimeError("tty is gone")

        with self.assertRaisesRegex(RuntimeError, "tty is gone"):
            await self.run_worker(KeyboardInputWorker(read_line=read_line))

    async def test_a_blocked_read_does_not_block_the_bus(self) -> None:
        release = threading.Event()
        self.addCleanup(release.set)

        def read_line(prompt: str) -> str:
            release.wait(TIMEOUT)
            raise EOFError

        task = asyncio.create_task(KeyboardInputWorker(read_line=read_line).run(self.out))
        await self.bus.publish(AskAgentCommand(query="from elsewhere"))
        await self.settle()  # dispatched while the reader is still blocked
        self.assertEqual(self.queries(), ["from elsewhere"])
        release.set()
        await asyncio.wait_for(task, TIMEOUT)

    async def test_the_reader_thread_never_keeps_the_process_alive(self) -> None:
        daemon: list[bool] = []

        def read_line(prompt: str) -> str:
            daemon.append(threading.current_thread().daemon)
            raise EOFError

        await self.run_worker(KeyboardInputWorker(read_line=read_line))
        self.assertEqual(daemon, [True])

    async def test_a_line_that_arrives_after_cancellation_is_dropped(self) -> None:
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def read_line(prompt: str) -> str:
            entered.set()
            release.wait(TIMEOUT)
            return "too late"

        with self.assertNoLogs("asyncio"):
            task = asyncio.create_task(KeyboardInputWorker(read_line=read_line).run(self.out))
            await asyncio.wait_for(asyncio.to_thread(entered.wait, TIMEOUT), TIMEOUT)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, TIMEOUT)
            release.set()  # the line arrives after the cancellation
            await asyncio.sleep(0.1)
        self.assertEqual(self.queries(), [])

    async def test_a_line_that_arrives_after_the_loop_closed_is_dropped_silently(self) -> None:
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def read_line(prompt: str) -> str:
            entered.set()
            release.wait(TIMEOUT)
            return "too late"

        def run_and_abandon() -> None:
            # like Ctrl-C: the loop stops while the reader thread is blocked in read_line
            async def main() -> None:
                out = Outbox(EventBus(), allowed=KeyboardInputWorker.publishes, owner="keyboard")
                task = asyncio.create_task(KeyboardInputWorker(read_line=read_line).run(out))
                await asyncio.to_thread(entered.wait, TIMEOUT)
                task.cancel()

            asyncio.run(main())
            finished.set()

        errors: list[type[BaseException]] = []

        def record(args: threading.ExceptHookArgs) -> None:
            errors.append(args.exc_type)

        previous_hook = threading.excepthook
        threading.excepthook = record
        try:
            runner = threading.Thread(target=run_and_abandon)
            runner.start()
            runner.join(TIMEOUT)
            self.assertTrue(finished.is_set())
            readers = [t for t in threading.enumerate() if t.name == "keyboard-input"]
            release.set()
            for reader in readers:
                reader.join(TIMEOUT)
        finally:
            threading.excepthook = previous_hook
        self.assertEqual(errors, [])  # no "Event loop is closed" from the reader thread


if __name__ == "__main__":
    unittest.main()
