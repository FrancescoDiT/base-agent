"""Behavioural tests for the bus, the state machine, the model worker and the logger.

Run with:  uv run python -m unittest discover -s tests -v
"""

import asyncio
import contextlib
import io
import unittest
from dataclasses import dataclass
from unittest.mock import MagicMock

import openai

from base_agent.agent.agent import StateMachine
from base_agent.agent.conversation import new_conversation
from base_agent.agent.state import AgentBusyError, MachineState
from base_agent.bus.bus_message import (
    AnswerGenerated,
    AskAgentCommand,
    BusMessage,
    CallModelCommand,
    Command,
    ErrorMessage,
    Event,
    QuerySubmitted,
    StateTransition,
)
from base_agent.bus.event_bus import EventBus
from base_agent.workers.react.llm.model_adapter import ModelTimeoutError, ModelWorker
from base_agent.workers.react.log.logger_worker import LoggerWorker
from tests.fake_openai import FakeOpenAIServer

TIMEOUT = 5.0


@dataclass(frozen=True, slots=True)
class CustomEvent(Event):
    pass


@dataclass(frozen=True, slots=True)
class CustomMessage(BusMessage):
    pass


class BusTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.server = FakeOpenAIServer()
        self.addCleanup(self.server.close)
        self.client = self.server.client()
        self.addAsyncCleanup(self.client.close)
        self.bus = EventBus()
        self.seen: list[BusMessage] = []
        self.bus_task: asyncio.Task[None] | None = None

    async def asyncTearDown(self) -> None:
        if self.bus_task:
            self.bus_task.cancel()
            await asyncio.gather(self.bus_task, return_exceptions=True)

    async def _record(self, msg: BusMessage) -> None:
        self.seen.append(msg)

    def run_bus(self) -> None:
        self.bus_task = asyncio.create_task(self.bus.run())

    async def settle(self) -> None:
        await asyncio.wait_for(self.bus.join(), TIMEOUT)

    def of(self, kind: type[BusMessage]) -> list:
        return [m for m in self.seen if isinstance(m, kind)]

    def transitions(self) -> list[tuple[str | None, str]]:
        return [(m.from_state, m.to_state) for m in self.of(StateTransition)]


class SubscriptionTests(BusTestCase):
    async def test_same_handler_twice_is_one_subscription(self) -> None:
        self.bus.subscribe(QuerySubmitted, self._record)
        self.bus.subscribe(QuerySubmitted, self._record)  # bound methods compare equal
        self.assertEqual(len(self.bus._subscribers[QuerySubmitted]), 1)

    async def test_handler_on_parent_and_child_runs_once(self) -> None:
        self.bus.subscribe(BusMessage, self._record)
        self.bus.subscribe(Event, self._record)
        self.bus.subscribe(QuerySubmitted, self._record)
        self.run_bus()
        await self.bus.publish(QuerySubmitted(query="q", request_id="r"))
        await self.settle()
        self.assertEqual(len(self.seen), 1)

    async def test_components_subscribe_exactly_once(self) -> None:
        LoggerWorker(self.bus)
        StateMachine(self.bus, new_conversation())
        ModelWorker(self.bus, self.client)
        counts = {t.__name__: len(h) for t, h in self.bus._subscribers.items()}
        self.assertEqual(
            counts,
            {
                "BusMessage": 1,
                "AskAgentCommand": 1,
                "AnswerGenerated": 1,
                "ErrorMessage": 1,
                "CallModelCommand": 1,
            },
        )

    async def test_building_a_component_twice_does_not_duplicate_deliveries(self) -> None:
        machine = StateMachine(self.bus, new_conversation())
        # re-registering the very same bound method is idempotent
        self.bus.subscribe(AskAgentCommand, machine._on_bus_message)
        self.assertEqual(len(self.bus._subscribers[AskAgentCommand]), 1)

    async def test_every_message_reaches_each_component_once(self) -> None:
        self.bus.subscribe(BusMessage, self._record)
        StateMachine(self.bus, new_conversation())
        ModelWorker(self.bus, self.client)
        self.run_bus()
        await self.bus.publish(AskAgentCommand(query="q"))
        await self.settle()
        ids = [id(m) for m in self.seen]
        self.assertEqual(len(ids), len(set(ids)), f"duplicated delivery: {[type(m).__name__ for m in self.seen]}")
        # Ask, 3x StateTransition, QuerySubmitted, CallModel, Trajectory, Answer
        self.assertEqual(len(self.seen), 8)

    async def test_routes_are_invalidated_by_subscribe(self) -> None:
        self.run_bus()
        late: list[BusMessage] = []

        async def late_handler(msg: BusMessage) -> None:
            late.append(msg)

        await self.bus.publish(CustomEvent())  # populates the route for CustomEvent
        await self.settle()
        self.bus.subscribe(Event, late_handler)
        await self.bus.publish(CustomEvent())
        await self.settle()
        self.assertEqual(len(late), 1)

    async def test_routes_are_bounded_by_message_types(self) -> None:
        self.bus.subscribe(BusMessage, self._record)
        self.run_bus()
        for _ in range(50):
            await self.bus.publish(CustomEvent())
        await self.settle()
        self.assertEqual(len(self.bus._routes), 1)


class RoutingTests(BusTestCase):
    async def test_hierarchy_routing(self) -> None:
        got: dict[str, list[str]] = {"bus": [], "event": [], "command": [], "exact": []}

        def make(key: str):
            async def handler(msg: BusMessage) -> None:
                got[key].append(type(msg).__name__)

            return handler

        self.bus.subscribe(BusMessage, make("bus"))
        self.bus.subscribe(Event, make("event"))
        self.bus.subscribe(Command, make("command"))
        self.bus.subscribe(QuerySubmitted, make("exact"))
        self.run_bus()
        await self.bus.publish(QuerySubmitted(query="q", request_id="r"))
        await self.bus.publish(AskAgentCommand(query="q"))
        await self.settle()
        self.assertEqual(got["bus"], ["QuerySubmitted", "AskAgentCommand"])
        self.assertEqual(got["event"], ["QuerySubmitted"])
        self.assertEqual(got["command"], ["AskAgentCommand"])
        self.assertEqual(got["exact"], ["QuerySubmitted"])

    async def test_error_message_has_priority_over_queued_traffic(self) -> None:
        self.bus.subscribe(BusMessage, self._record)
        # queued before the dispatcher starts, so ordering is decided by the queue alone
        self.bus.publish_nowait(CustomEvent())
        self.bus.publish_nowait(ErrorMessage(source="t", error=RuntimeError("x")))
        self.run_bus()
        await self.settle()
        self.assertIsInstance(self.seen[0], ErrorMessage)


class ErrorHandlingTests(BusTestCase):
    async def test_failing_handler_becomes_error_message(self) -> None:
        async def boom(msg: BusMessage) -> None:
            raise ValueError("boom")

        self.bus.subscribe(CustomEvent, boom)
        self.bus.subscribe(ErrorMessage, self._record)
        self.run_bus()
        await self.bus.publish(CustomEvent())
        await self.settle()  # join must also wait for the ErrorMessage
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, ValueError)
        self.assertIs(error.trigger, CustomEvent)
        self.assertIn("boom", error.source)
        self.assertIsNone(error.request_id)

    async def test_failing_command_handler_carries_the_request_id(self) -> None:
        async def boom(msg: CallModelCommand) -> None:
            raise ValueError("boom")

        self.bus.subscribe(CallModelCommand, boom)
        self.bus.subscribe(ErrorMessage, self._record)
        self.run_bus()
        await self.bus.publish(CallModelCommand(query="q", request_id="r1", messages=()))
        await self.settle()
        (error,) = self.of(ErrorMessage)
        self.assertEqual(error.request_id, "r1")

    async def test_failing_error_handler_does_not_loop(self) -> None:
        calls = 0

        async def bad_error_handler(msg: ErrorMessage) -> None:
            nonlocal calls
            calls += 1
            raise RuntimeError("logger is broken")

        self.bus.subscribe(ErrorMessage, bad_error_handler)
        self.run_bus()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.bus.publish_nowait(ErrorMessage(source="t", error=RuntimeError("x")))
            await self.settle()
        self.assertEqual(calls, 1)
        self.assertIn("logger is broken", stderr.getvalue())

    async def test_other_handlers_still_run_when_one_fails(self) -> None:
        async def boom(msg: BusMessage) -> None:
            raise ValueError("boom")

        self.bus.subscribe(CustomEvent, boom)
        self.bus.subscribe(CustomEvent, self._record)
        self.run_bus()
        await self.bus.publish(CustomEvent())
        await self.settle()
        self.assertEqual(len(self.of(CustomEvent)), 1)


class AgentFlowTests(BusTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.bus.subscribe(BusMessage, self._record)  # sees everything, like the logger
        self.machine = StateMachine(self.bus, new_conversation())
        self.server.delay = 0.3
        self.model = ModelWorker(self.bus, self.client)

    async def test_happy_path_trajectory(self) -> None:
        self.run_bus()
        await self.machine.start()
        await self.bus.publish(AskAgentCommand(query="q"))
        await self.settle()
        self.assertEqual(self.transitions(), [(None, "IDLE"), ("IDLE", "REASONING"), ("REASONING", "IDLE")])
        self.assertEqual(self.machine.state_name, "IDLE")
        self.assertEqual(self.of(ErrorMessage), [])
        # the StateTransition comes before what the state publishes from on_enter
        order = [type(m).__name__ for m in self.seen]
        self.assertLess(order.index("StateTransition"), order.index("QuerySubmitted"))
        self.assertLess(order.index("QuerySubmitted"), order.index("CallModelCommand"))

    async def test_message_before_start_does_not_enter_idle_twice(self) -> None:
        self.run_bus()
        await self.bus.publish(AskAgentCommand(query="q"))  # races with start()
        await self.machine.start()
        await self.machine.start()  # idempotent
        await self.settle()
        self.assertEqual([t for t in self.transitions() if t == (None, "IDLE")], [(None, "IDLE")])
        self.assertEqual(len(self.of(QuerySubmitted)), 1)
        self.assertEqual(self.machine.state_name, "IDLE")

    async def test_model_failure_returns_to_idle(self) -> None:
        self.run_bus()
        await self.machine.start()
        self.server.status = 500
        await self.bus.publish(AskAgentCommand(query="q"))
        await self.settle()
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, openai.InternalServerError)
        self.assertIn("model down", str(error.error))
        self.assertIsNotNone(error.request_id)
        self.assertEqual(self.machine.state_name, "IDLE")
        self.assertEqual(self.of(AnswerGenerated), [])

    async def test_model_timeout_is_reported_and_ends_the_turn(self) -> None:
        self.model._call_timeout = 0.05
        self.run_bus()
        await self.machine.start()
        await self.bus.publish(AskAgentCommand(query="q"))
        await self.settle()
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, ModelTimeoutError)
        self.assertEqual(self.machine.state_name, "IDLE")

    async def test_busy_query_is_reported_without_aborting_the_turn(self) -> None:
        self.run_bus()
        await self.machine.start()
        await self.bus.publish(AskAgentCommand(query="first"))
        await self.bus.publish(AskAgentCommand(query="second"))
        await asyncio.sleep(0.1)  # mid-turn: the model answers after 0.3s
        self.assertEqual(len(self.of(ErrorMessage)), 1)
        self.assertEqual(self.machine.state_name, "REASONING")
        await self.settle()
        (busy,) = self.of(ErrorMessage)
        self.assertIsInstance(busy.error, AgentBusyError)
        self.assertIsNone(busy.request_id)
        self.assertEqual(len(self.of(AnswerGenerated)), 1)
        self.assertEqual(self.machine.state_name, "IDLE")

    async def test_stale_answer_does_not_close_the_current_turn(self) -> None:
        self.run_bus()
        await self.machine.start()
        await self.bus.publish(AskAgentCommand(query="q"))
        await self.bus.publish(AnswerGenerated(answer="late", request_id="stale"))
        await asyncio.sleep(0.1)  # the stale one has been processed, the real one not yet
        self.assertEqual(self.machine.state_name, "REASONING")
        await self.settle()
        self.assertEqual(self.machine.state_name, "IDLE")
        order = [m for m in self.seen if isinstance(m, (AnswerGenerated, StateTransition))]
        closing = next(i for i, m in enumerate(order) if isinstance(m, StateTransition) and m.from_state == "REASONING")
        self.assertNotEqual(order[closing - 1].request_id, "stale")

    async def test_unrelated_error_does_not_close_the_turn(self) -> None:
        self.run_bus()
        await self.machine.start()
        await self.bus.publish(AskAgentCommand(query="q"))
        await self.bus.publish(ErrorMessage(source="x", error=RuntimeError("other"), request_id="not-ours"))
        await asyncio.sleep(0.1)
        self.assertEqual(self.machine.state_name, "REASONING")
        await self.settle()
        self.assertEqual(len(self.of(AnswerGenerated)), 1)

    async def test_observer_failure_does_not_abort_the_turn(self) -> None:
        async def broken_observer(msg: QuerySubmitted) -> None:
            raise RuntimeError("observer down")

        self.bus.subscribe(QuerySubmitted, broken_observer)
        self.run_bus()
        await self.machine.start()
        await self.bus.publish(AskAgentCommand(query="q"))
        await asyncio.sleep(0.1)
        self.assertEqual(len(self.of(ErrorMessage)), 1)
        self.assertEqual(self.machine.state_name, "REASONING")
        await self.settle()
        self.assertEqual(len(self.of(AnswerGenerated)), 1)
        self.assertEqual(self.machine.state_name, "IDLE")

    async def test_failing_on_enter_rolls_back_to_idle(self) -> None:
        class Broken(MachineState):
            name = "BROKEN"

            async def on_enter(self, previous: str | None) -> None:
                raise RuntimeError("cannot enter")

            async def handle_event(self, msg: BusMessage) -> None:
                pass

        self.run_bus()
        await self.machine.start()
        async with self.machine._lock:
            await self.machine.transition_to(Broken(self.machine))
        await self.settle()
        self.assertEqual(self.machine.state_name, "IDLE")
        (error,) = self.of(ErrorMessage)
        self.assertEqual(str(error.error), "cannot enter")
        self.assertIn(("BROKEN", "IDLE"), self.transitions())
        await self.bus.publish(AskAgentCommand(query="q"))  # still usable afterwards
        await self.settle()
        self.assertEqual(len(self.of(AnswerGenerated)), 1)

    async def test_transition_requires_the_lock(self) -> None:
        with self.assertRaises(RuntimeError):
            await self.machine.transition_to(MagicMock(spec=MachineState))

    async def test_sequential_turns(self) -> None:
        self.server.delay = 0
        self.run_bus()
        await self.machine.start()
        for q in ("a", "b", "c"):
            await self.bus.publish(AskAgentCommand(query=q))
            await self.settle()
        self.assertEqual(len(self.of(AnswerGenerated)), 3)
        self.assertEqual(len({a.request_id for a in self.of(AnswerGenerated)}), 3)
        self.assertEqual(self.machine.state_name, "IDLE")


class LoggerTests(BusTestCase):
    def render(self, msg: BusMessage) -> str:
        return LoggerWorker(self.bus)._render(msg)

    async def test_renderer_is_chosen_by_most_specific_type(self) -> None:
        err = ErrorMessage(source="src", error=ValueError("bad"), trigger=CallModelCommand, request_id="r1")
        cases = [
            (AskAgentCommand(query="q"), "COMMAND  AskAgent"),
            (CallModelCommand(query="q", request_id="r1", messages=()), "COMMAND  CallModel"),
            (QuerySubmitted(query="q", request_id="r1"), "EVENT    QuerySubmitted"),
            (AnswerGenerated(answer="a", request_id="r1"), "EVENT    AnswerGenerated"),
            (StateTransition(from_state=None, to_state="IDLE"), "STATE    (start) -> IDLE"),
            (err, "ERROR    src"),
        ]
        for msg, expected in cases:
            with self.subTest(type(msg).__name__):
                self.assertTrue(self.render(msg).startswith(expected), self.render(msg))
        self.assertIn("#r1 on CallModelCommand: ValueError: bad", self.render(err))

    async def test_unknown_types_fall_back_to_the_closest_ancestor(self) -> None:
        self.assertTrue(self.render(CustomEvent()).startswith("EVENT    CustomEvent"))
        self.assertTrue(self.render(CustomMessage()).startswith("MSG      CustomMessage"))

    async def test_logger_prints_one_line_per_message_and_shows_errors(self) -> None:
        LoggerWorker(self.bus)
        machine = StateMachine(self.bus, new_conversation())
        ModelWorker(self.bus, self.client)
        self.run_bus()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            await machine.start()
            await self.bus.publish(AskAgentCommand(query="q"))
            await self.settle()
            self.server.status = 500
            await self.bus.publish(AskAgentCommand(query="q2"))
            await self.settle()
        lines = out.getvalue().strip().splitlines()
        # turn 1: Ask, 3x State, Query, CallModel, Trajectory, Answer; turn 2: Ask, 2x State, Query, CallModel, Error
        self.assertEqual(len(lines), 8 + 6)
        self.assertTrue(any("ERROR" in line and "model down" in line for line in lines))


if __name__ == "__main__":
    unittest.main()
