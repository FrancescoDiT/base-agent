"""Shared test scaffolding: a bus harness, an in-memory model, scripted keyboards, child envs."""

import asyncio
import os
import unittest
from collections.abc import Callable
from typing import Final

from base_agent.agent.conversation import Conversation
from base_agent.agent.messages import AnswerGenerated, CallModelCommand, StateTransition
from base_agent.agent.state import IdleState
from base_agent.agent.state_machine import StateMachine
from base_agent.bus.bus_message import BusMessage
from base_agent.bus.event_bus import EventBus
from base_agent.bus.handlers import on
from base_agent.bus.outbox import Outbox
from base_agent.workers.reactive_worker import ReactiveWorker
from tests.fake_openai import API_KEY, FakeOpenAIServer

TIMEOUT: Final = 5.0


async def until(predicate: Callable[[], object]) -> None:
    """Wait for a condition instead of sleeping a fixed time. It polls: the condition is the state of
    another component, with no event to await."""
    async with asyncio.timeout(TIMEOUT):
        while not predicate():  # noqa: ASYNC110
            await asyncio.sleep(0.005)


def scripted(*lines: str) -> Callable[[str], str]:
    """A read_line that returns the given lines, then raises EOFError like input() on Ctrl-D."""
    it = iter(lines)

    def read_line(prompt: str) -> str:
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    return read_line


def child_env(server: FakeOpenAIServer, **extra: str) -> dict[str, str]:
    """Environment of a child agent process: an allowlist of the parent's, never its OPENAI_*
    variables (a real key must not leak into tests), pointed at the fake server."""
    keep = ("PATH", "HOME", "LANG", "LC_ALL", "SYSTEMROOT", "TMPDIR", "VIRTUAL_ENV", "PYTHONPATH")
    env = {name: os.environ[name] for name in keep if name in os.environ}
    return (
        env
        | {
            "OPENAI_API_KEY": API_KEY,
            "OPENAI_BASE_URL": server.base_url,
            "NO_PROXY": "127.0.0.1,localhost",
            "PYTHONUNBUFFERED": "1",
        }
        | extra
    )


class EchoModel(ReactiveWorker):
    """An in-memory model: answers "Echo: <query>", fails on the query "fail", and holds every
    reply while `gate` is cleared."""

    def __init__(self) -> None:
        self.calls: list[CallModelCommand] = []
        self.gate = asyncio.Event()
        self.gate.set()

    @on(CallModelCommand)
    async def _reply(self, msg: CallModelCommand, out: Outbox) -> None:
        self.calls.append(msg)
        await self.gate.wait()
        if msg.query == "fail":
            raise RuntimeError("model down")
        await out.publish(AnswerGenerated(answer=f"Echo: {msg.query}", request_id=msg.request_id))


class BusTestCase(unittest.IsolatedAsyncioTestCase):
    """A bus whose every message is recorded in `seen`. Call run_bus() to start dispatching."""

    async def asyncSetUp(self) -> None:
        self.bus = EventBus()
        self.seen: list[BusMessage] = []
        self.bus.subscribe(BusMessage, self._record)
        self._bus_task: asyncio.Task[None] | None = None

    async def asyncTearDown(self) -> None:
        if self._bus_task is not None:
            self._bus_task.cancel()
            await asyncio.gather(self._bus_task, return_exceptions=True)

    async def _record(self, msg: BusMessage) -> None:
        self.seen.append(msg)

    def run_bus(self) -> None:
        self._bus_task = asyncio.create_task(self.bus.run())

    async def settle(self) -> None:
        await asyncio.wait_for(self.bus.join(), TIMEOUT)

    def of[M: BusMessage](self, kind: type[M]) -> list[M]:
        return [m for m in self.seen if isinstance(m, kind)]

    def transitions(self) -> list[tuple[str | None, str]]:
        return [(m.from_state, m.to_state) for m in self.of(StateTransition)]

    def machine(self, conversation: Conversation | None = None, *, turn_timeout: float | None = None) -> StateMachine:
        return StateMachine(
            self.bus,
            conversation if conversation is not None else Conversation(),
            initial=IdleState,
            turn_timeout=turn_timeout,
        )
