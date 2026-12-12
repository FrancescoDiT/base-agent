"""Unit tests of the worker contracts (reactive and active) and of the AgentRuntime."""

import asyncio
import unittest
from dataclasses import dataclass

from base_agent.agent.messages import AnswerGenerated, AskAgentCommand, CallModelCommand
from base_agent.bus import (
    BusMessage,
    Command,
    ErrorMessage,
    Event,
    Outbox,
    OutboxClosedError,
    PublishNotAllowedError,
    on,
)
from base_agent.runtime import AgentRuntime, attach
from base_agent.workers import ActiveWorker, ReactiveWorker
from tests.support import TIMEOUT, BusTestCase, EchoModel


@dataclass(frozen=True, slots=True)
class Ping(Event):
    pass


@dataclass(frozen=True, slots=True)
class Pong(Event):
    pass


class PingPong(ReactiveWorker):
    def __init__(self) -> None:
        self.kept: Outbox | None = None

    @on(Ping)
    async def _pong(self, msg: Ping, out: Outbox) -> None:
        self.kept = out
        await out.publish(Pong())


class ReactiveWorkerContractTests(BusTestCase):
    async def test_reactions_are_subscribed_by_attach_and_publish_through_their_outbox(self) -> None:
        attach(self.bus, PingPong())
        self.run_bus()
        await self.bus.publish(Ping())
        await self.settle()
        self.assertEqual(len(self.of(Pong)), 1)

    async def test_attaching_the_same_worker_twice_does_not_duplicate_deliveries(self) -> None:
        worker = PingPong()
        attach(self.bus, worker)
        attach(self.bus, worker)
        self.run_bus()
        await self.bus.publish(Ping())
        await self.settle()
        self.assertEqual(len(self.of(Pong)), 1)

    async def test_the_outbox_is_closed_once_the_reaction_returns(self) -> None:
        worker = PingPong()
        attach(self.bus, worker)
        self.run_bus()
        await self.bus.publish(Ping())
        await self.settle()
        assert worker.kept is not None
        with self.assertRaises(OutboxClosedError):
            await worker.kept.publish(Pong())  # acting on its own, outside a summons

    async def test_a_reactive_worker_cannot_give_orders(self) -> None:
        class Rogue(ReactiveWorker):
            @on(Ping)
            async def _order(self, msg: Ping, out: Outbox) -> None:
                await out.publish(CallModelCommand(query="q", request_id="r", messages=()))

        attach(self.bus, Rogue())
        self.run_bus()
        await self.bus.publish(Ping())
        await self.settle()
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, PublishNotAllowedError)
        self.assertEqual(self.of(CallModelCommand), [])

    def test_the_contract_is_checked_when_the_class_is_created(self) -> None:
        with self.assertRaisesRegex(TypeError, "state machine"):

            class Bypass(ReactiveWorker):  # executing a request to the agent bypasses the gate
                @on(AskAgentCommand)
                async def _ask(self, msg: AskAgentCommand, out: Outbox) -> None: ...

        with self.assertRaises(TypeError):

            class Orders(ReactiveWorker):
                publishes = (Command,)

    def test_a_worker_without_reactions_is_refused(self) -> None:
        class Idle(ReactiveWorker):
            pass

        with self.assertRaises(TypeError):
            Idle().reactions()

    async def test_a_reactive_worker_may_observe_every_message(self) -> None:
        seen: list[BusMessage] = []

        class Observer(ReactiveWorker):
            @on(BusMessage)
            async def _see(self, msg: BusMessage, out: Outbox) -> None:
                seen.append(msg)

        attach(self.bus, Observer())
        self.run_bus()
        await self.bus.publish(Ping())
        await self.settle()
        self.assertEqual([type(m) for m in seen], [Ping])


class ActiveWorkerContractTests(unittest.TestCase):
    def test_a_subclass_without_run_cannot_be_instantiated(self) -> None:
        class NoRun(ActiveWorker):
            pass

        with self.assertRaises(TypeError):
            NoRun()  # ty: ignore[abstract-class-instantiation]

    def test_an_active_worker_may_not_declare_orders_for_workers(self) -> None:
        with self.assertRaises(TypeError):

            class Orders(ActiveWorker):
                publishes = (CallModelCommand,)

                async def run(self, out: Outbox) -> None: ...


class Producer(ActiveWorker):
    def __init__(self, *messages: BusMessage) -> None:
        self.messages = messages

    async def run(self, out: Outbox) -> None:
        for msg in self.messages:
            await out.publish(msg)


class Forever(ActiveWorker):
    def __init__(self) -> None:
        self.cancelled = False

    async def run(self, out: Outbox) -> None:
        try:
            await asyncio.sleep(TIMEOUT * 10)
        finally:
            self.cancelled = True


class Crashing(ActiveWorker):
    async def run(self, out: Outbox) -> None:
        raise RuntimeError("tty is gone")


class AgentRuntimeTests(BusTestCase):
    async def test_runs_until_every_active_worker_returns_then_drains(self) -> None:
        model = EchoModel()
        runtime = AgentRuntime(
            self.bus, self.machine(), reactive=[model], active=[Producer(AskAgentCommand(query="a"))]
        )
        self.assertTrue(await asyncio.wait_for(runtime.run(), TIMEOUT))
        self.assertEqual([m.answer for m in self.of(AnswerGenerated)], ["Echo: a"])  # drained before return
        self.assertEqual(self.transitions()[0], (None, "IDLE"))  # the machine started before the input
        self.assertEqual(runtime.machine.state_name, "IDLE")

    async def test_an_active_worker_failure_is_reported_and_stops_the_others(self) -> None:
        forever = Forever()
        runtime = AgentRuntime(self.bus, self.machine(), active=[forever, Crashing()])
        self.assertFalse(await asyncio.wait_for(runtime.run(), TIMEOUT))
        (error,) = self.of(ErrorMessage)
        self.assertEqual(error.source, "Crashing.run")
        self.assertEqual(str(error.error), "tty is gone")
        self.assertTrue(forever.cancelled)

    async def test_an_active_worker_cannot_give_orders_to_workers(self) -> None:
        rogue = Producer(CallModelCommand(query="q", request_id="r", messages=()))
        runtime = AgentRuntime(self.bus, self.machine(), reactive=[EchoModel()], active=[rogue])
        self.assertFalse(await asyncio.wait_for(runtime.run(), TIMEOUT))
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, PublishNotAllowedError)
        self.assertEqual(self.of(CallModelCommand), [])

    async def test_drain_gives_up_after_the_shutdown_timeout(self) -> None:
        model = EchoModel()
        model.gate.clear()  # the turn never finishes
        runtime = AgentRuntime(
            self.bus,
            self.machine(),
            reactive=[model],
            active=[Producer(AskAgentCommand(query="a"))],
            shutdown_timeout=0.05,
        )
        with self.assertLogs("base_agent.runtime", "WARNING"):
            self.assertTrue(await asyncio.wait_for(runtime.run(), TIMEOUT))
        self.assertEqual(runtime.machine.state_name, "REASONING")

    def test_shutdown_timeout_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            AgentRuntime(self.bus, self.machine(), shutdown_timeout=0)


if __name__ == "__main__":
    unittest.main()
