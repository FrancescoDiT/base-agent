"""Behavioural tests for the bus, the state machine and the logger.

Run with:  uv run python -m unittest discover -s tests -v
"""

import asyncio
import contextlib
import io
import unittest
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock

from base_agent.agent.agent import StateMachine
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
    ThoughtGenerated,
)
from base_agent.bus.event_bus import EventBus
from base_agent.workers.log.logger_worker import LoggerWorker
from base_agent.model_woker import ModelTimeoutError, ModelWorker
from base_agent.agent.state import MachineState, MaxStepsExceeded

TIMEOUT = 5.0


@dataclass(frozen=True, slots=True)
class CustomEvent(Event):
    pass


@dataclass(frozen=True, slots=True)
class CustomMessage(BusMessage):
    pass


class BusTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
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
        StateMachine(self.bus)
        ModelWorker(self.bus)
        counts = {t.__name__: len(h) for t, h in self.bus._subscribers.items()}
        self.assertEqual(
            counts,
            {
                "BusMessage": 1,
                "AskAgentCommand": 1,
                "ThoughtGenerated": 1,
                "AnswerGenerated": 1,
                "ErrorMessage": 1,
                "CallModelCommand": 1,
            },
        )

    async def test_every_message_reaches_each_component_once(self) -> None:
        self.bus.subscribe(BusMessage, self._record)
        StateMachine(self.bus)
        ModelWorker(self.bus)
        self.run_bus()
        await self.bus.publish(AskAgentCommand(query="q"))
        await self.settle()
        # the same message instance must never be delivered twice to the same handler
        ids = [id(m) for m in self.seen]
        self.assertEqual(len(ids), len(set(ids)), f"duplicated delivery: {[type(m).__name__ for m in self.seen]}")
        self.assertEqual(len(self.seen), 11)  # Ask, 3x State, Query, 3x CallModel, 2x Thought, Answer

    async def test_cache_is_invalidated_by_subscribe(self) -> None:
        self.run_bus()
        late: list[BusMessage] = []

        async def late_handler(msg: BusMessage) -> None:
            late.append(msg)

        await self.bus.publish(CustomEvent())  # populates the cache for CustomEvent
        await self.settle()
        self.bus.subscribe(Event, late_handler)
        await self.bus.publish(CustomEvent())
        await self.settle()
        self.assertEqual(len(late), 1)

    async def test_cache_is_bounded_by_message_types(self) -> None:
        self.bus.subscribe(BusMessage, self._record)
        self.run_bus()
        for _ in range(50):
            await self.bus.publish(CustomEvent())
        await self.settle()
        self.assertEqual(len(self.bus._cache), 1)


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
        self.machine = StateMachine(self.bus)
        # 3 model calls of 0.15s: tests that sleep 0.1s are guaranteed to be mid-turn
        self.model = ModelWorker(self.bus, step_delay=0.15)

    async def test_happy_path_trajectory(self) -> None:
        self.run_bus()
        await self.machine.start()
        await self.bus.publish(AskAgentCommand(query="q"))
        await self.settle()
        self.assertEqual(self.transitions(), [(None, "IDLE"), ("IDLE", "REASONING"), ("REASONING", "IDLE")])
        self.assertEqual(self.machine.state_name, "IDLE")
        self.assertEqual(self.of(ErrorMessage), [])
        # StateTransition comes before what the state publishes from on_enter
        order = [type(m).__name__ for m in self.seen]
        self.assertLess(order.index("StateTransition"), order.index("QuerySubmitted"))
        self.assertLess(order.index("QuerySubmitted"), order.index("CallModelCommand"))

    async def test_message_before_start_does_not_enter_idle_twice(self) -> None:
        self.run_bus()
        await self.bus.publish(AskAgentCommand(query="q"))  # races with start()
        await self.machine.start()
        await self.machine.start()  # idempotent
        await self.settle()
        entered_idle_first = [t for t in self.transitions() if t == (None, "IDLE")]
        self.assertEqual(len(entered_idle_first), 1)
        self.assertEqual(self.machine.state_name, "IDLE")
        self.assertEqual(len(self.of(AnswerGenerated)), 1)

    async def test_model_failure_returns_to_idle(self) -> None:
        self.run_bus()
        await self.machine.start()
        self.model._generate = AsyncMock(side_effect=RuntimeError("model down"))
        await self.bus.publish(AskAgentCommand(query="q"))
        await self.settle()
        (error,) = self.of(ErrorMessage)
        self.assertEqual(str(error.error), "model down")
        self.assertIsNotNone(error.request_id)
        self.assertEqual(self.machine.state_name, "IDLE")
        self.assertEqual(self.of(AnswerGenerated), [])

    async def test_busy_query_is_reported_without_aborting_the_turn(self) -> None:
        self.run_bus()
        await self.machine.start()
        await self.bus.publish(AskAgentCommand(query="first"))
        await self.bus.publish(AskAgentCommand(query="second"))
        # mid-turn (the model answers after 0.5s): the busy error must not have closed it
        await asyncio.sleep(0.1)
        self.assertEqual(len(self.of(ErrorMessage)), 1)
        self.assertEqual(self.machine.state_name, "REASONING")
        await self.settle()
        (busy,) = self.of(ErrorMessage)
        self.assertEqual(type(busy.error).__name__, "AgentBusyError")
        self.assertIsNone(busy.request_id)
        self.assertEqual(len(self.of(AnswerGenerated)), 1)  # first turn completed
        self.assertEqual(self.machine.state_name, "IDLE")

    async def test_stale_answer_does_not_close_the_current_turn(self) -> None:
        self.run_bus()
        await self.machine.start()
        await self.bus.publish(AskAgentCommand(query="q"))
        await self.bus.publish(AnswerGenerated(answer="late", request_id="stale"))
        # well before the real answer (0.5s): the stale one has been processed by now
        await asyncio.sleep(0.1)
        self.assertEqual(self.machine.state_name, "REASONING")
        await self.settle()
        self.assertEqual(self.machine.state_name, "IDLE")
        # the turn was closed by the real answer: it precedes the REASONING -> IDLE transition
        order = [m for m in self.seen if isinstance(m, (AnswerGenerated, StateTransition))]
        closing = next(i for i, m in enumerate(order) if isinstance(m, StateTransition) and m.from_state == "REASONING")
        self.assertNotEqual(order[closing - 1].request_id, "stale")

    async def test_observer_failure_does_not_abort_the_turn(self) -> None:
        async def broken_observer(msg: QuerySubmitted) -> None:
            raise RuntimeError("observer down")

        self.bus.subscribe(QuerySubmitted, broken_observer)
        self.run_bus()
        await self.machine.start()
        await self.bus.publish(AskAgentCommand(query="q"))
        await asyncio.sleep(0.1)  # mid-turn: the observer error is already on the bus
        self.assertEqual(len(self.of(ErrorMessage)), 1)
        self.assertEqual(self.machine.state_name, "REASONING")
        await self.settle()
        self.assertEqual(len(self.of(ErrorMessage)), 1)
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
        # and the agent is still usable afterwards
        await self.bus.publish(AskAgentCommand(query="q"))
        await self.settle()
        self.assertEqual(len(self.of(AnswerGenerated)), 1)

    async def test_transition_requires_the_lock(self) -> None:
        with self.assertRaises(RuntimeError):
            await self.machine.transition_to(MagicMock(spec=MachineState))

    async def test_sequential_turns(self) -> None:
        self.run_bus()
        await self.machine.start()
        for q in ("a", "b", "c"):
            await self.bus.publish(AskAgentCommand(query=q))
            await self.settle()
        self.assertEqual(len(self.of(AnswerGenerated)), 3)
        self.assertEqual(len({a.request_id for a in self.of(AnswerGenerated)}), 3)
        self.assertEqual(self.machine.state_name, "IDLE")


class LoopTests(BusTestCase):
    """The agent loop: ReasoningState re-calls the model until an answer or max_steps."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.bus.subscribe(BusMessage, self._record)

    def build(self, *, max_steps: int = 5, **model_kwargs) -> tuple[StateMachine, ModelWorker]:
        machine = StateMachine(self.bus, max_steps=max_steps)
        return machine, ModelWorker(self.bus, **{"step_delay": 0.01, **model_kwargs})

    def build_manual(self, max_steps: int = 5) -> StateMachine:
        """A machine whose model is silent: the test plays the model by publishing replies."""

        async def silent(msg: CallModelCommand) -> None:
            pass

        self.bus.subscribe(CallModelCommand, silent)
        return StateMachine(self.bus, max_steps=max_steps)

    async def start_turn(self, machine: StateMachine, query: str = "q") -> str:
        self.run_bus()
        await machine.start()
        await self.bus.publish(AskAgentCommand(query=query))
        await self.settle()
        return self.of(QuerySubmitted)[0].request_id

    async def test_loop_threads_step_and_history(self) -> None:
        machine, _ = self.build(thinking_steps=2)
        await self.start_turn(machine)
        calls = self.of(CallModelCommand)
        thoughts = [t.thought for t in self.of(ThoughtGenerated)]
        self.assertEqual([c.step for c in calls], [1, 2, 3])
        self.assertEqual([c.history for c in calls], [(), (thoughts[0],), (thoughts[0], thoughts[1])])
        self.assertEqual(len({c.request_id for c in calls}), 1)
        self.assertEqual(len(self.of(AnswerGenerated)), 1)
        self.assertEqual(self.of(ErrorMessage), [])
        # the whole loop happens inside REASONING: no transition between model calls
        self.assertEqual(self.transitions(), [(None, "IDLE"), ("IDLE", "REASONING"), ("REASONING", "IDLE")])

    async def test_model_that_answers_immediately_is_a_single_call(self) -> None:
        machine, _ = self.build(thinking_steps=0)
        await self.start_turn(machine)
        self.assertEqual([c.step for c in self.of(CallModelCommand)], [1])
        self.assertEqual(self.of(ThoughtGenerated), [])
        self.assertEqual(len(self.of(AnswerGenerated)), 1)

    async def test_max_steps_aborts_the_turn(self) -> None:
        machine, _ = self.build(max_steps=2, thinking_steps=10)
        rid = await self.start_turn(machine)
        self.assertEqual([c.step for c in self.of(CallModelCommand)], [1, 2])
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, MaxStepsExceeded)
        self.assertEqual(error.request_id, rid)
        self.assertEqual(self.of(AnswerGenerated), [])
        self.assertEqual(machine.state_name, "IDLE")

    async def test_answer_on_the_last_allowed_step_succeeds(self) -> None:
        machine, _ = self.build(max_steps=3, thinking_steps=2)
        await self.start_turn(machine)
        self.assertEqual([c.step for c in self.of(CallModelCommand)], [1, 2, 3])
        self.assertEqual(self.of(ErrorMessage), [])
        self.assertEqual(len(self.of(AnswerGenerated)), 1)

    async def test_duplicate_foreign_and_late_replies_do_not_trigger_calls(self) -> None:
        machine = self.build_manual()
        rid = await self.start_turn(machine)
        thought = ThoughtGenerated(thought="t", request_id=rid, step=1)
        await self.bus.publish(thought)
        await self.bus.publish(thought)  # duplicate of a step already consumed
        await self.bus.publish(ThoughtGenerated(thought="x", request_id="other", step=2))  # foreign turn
        await self.bus.publish(ThoughtGenerated(thought="y", request_id=rid, step=9))  # not the call in flight
        await self.settle()
        calls = self.of(CallModelCommand)
        self.assertEqual([c.step for c in calls], [1, 2])
        self.assertEqual(calls[1].history, ("t",))
        self.assertEqual(machine.state_name, "REASONING")
        # the turn ends; a thought arriving afterwards is ignored
        await self.bus.publish(AnswerGenerated(answer="a", request_id=rid))
        await self.settle()
        self.assertEqual(machine.state_name, "IDLE")
        await self.bus.publish(ThoughtGenerated(thought="late", request_id=rid, step=2))
        await self.settle()
        self.assertEqual(len(self.of(CallModelCommand)), 2)
        self.assertEqual(machine.state_name, "IDLE")
        self.assertEqual(self.of(ErrorMessage), [])

    async def test_model_failure_mid_loop_ends_the_turn(self) -> None:
        machine, model = self.build(thinking_steps=3)
        real_generate = model._generate

        async def flaky(msg: CallModelCommand) -> tuple[str, bool]:
            if msg.step == 2:
                raise RuntimeError("model down")
            return await real_generate(msg)

        model._generate = flaky
        rid = await self.start_turn(machine)
        self.assertEqual([c.step for c in self.of(CallModelCommand)], [1, 2])
        (error,) = self.of(ErrorMessage)
        self.assertEqual(error.request_id, rid)
        self.assertEqual(str(error.error), "model down")
        self.assertEqual(self.of(AnswerGenerated), [])
        self.assertEqual(machine.state_name, "IDLE")

    async def test_model_timeout_aborts_the_turn(self) -> None:
        machine, _ = self.build(call_timeout=0.05, step_delay=5.0)
        rid = await self.start_turn(machine)
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, ModelTimeoutError)
        self.assertEqual(error.request_id, rid)
        self.assertEqual(self.of(AnswerGenerated), [])
        self.assertEqual(machine.state_name, "IDLE")

    async def test_exception_in_the_loop_does_not_leave_the_turn_hanging(self) -> None:
        machine = self.build_manual()
        real_publish = machine.publish

        async def failing_publish(msg: BusMessage) -> None:
            if isinstance(msg, CallModelCommand) and msg.step == 2:
                raise RuntimeError("publish down")
            await real_publish(msg)

        machine.publish = failing_publish
        rid = await self.start_turn(machine)
        await self.bus.publish(ThoughtGenerated(thought="t", request_id=rid, step=1))
        await self.settle()
        (error,) = self.of(ErrorMessage)  # reported once: by the machine, not also by the bus
        self.assertEqual(str(error.error), "publish down")
        self.assertEqual(error.request_id, rid)
        self.assertEqual(machine.state_name, "IDLE")
        self.assertIn(("REASONING", "IDLE"), self.transitions())

    async def test_each_turn_starts_with_fresh_step_and_history(self) -> None:
        machine, _ = self.build(thinking_steps=1)
        self.run_bus()
        await machine.start()
        for q in ("a", "b"):
            await self.bus.publish(AskAgentCommand(query=q))
            await self.settle()
        calls = self.of(CallModelCommand)
        self.assertEqual(len(calls), 4)
        firsts = [c for c in calls if c.step == 1]
        self.assertEqual(len(firsts), 2)
        self.assertTrue(all(c.history == () for c in firsts))

    def test_max_steps_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            StateMachine(EventBus(), max_steps=0)


class LoggerTests(BusTestCase):
    def render(self, msg: BusMessage) -> str:
        logger = LoggerWorker(self.bus)
        return logger._render(msg)

    async def test_renderer_is_chosen_by_most_specific_type(self) -> None:
        err = ErrorMessage(source="src", error=ValueError("bad"), trigger=CallModelCommand, request_id="r1")
        cases = [
            (AskAgentCommand(query="q"), "COMMAND  AskAgent"),
            (CallModelCommand(query="q", request_id="r1", step=2), "COMMAND  CallModel       #r1 step=2"),
            (QuerySubmitted(query="q", request_id="r1"), "EVENT    QuerySubmitted"),
            (ThoughtGenerated(thought="t", request_id="r1", step=2), "EVENT    Thought         #r1 step=2"),
            (AnswerGenerated(answer="a", request_id="r1"), "EVENT    AnswerGenerated"),
            (StateTransition(from_state=None, to_state="IDLE"), "STATE    (start) -> IDLE"),
            (err, "ERROR    src #r1 on CallModelCommand: ValueError: bad"),
        ]
        for msg, expected in cases:
            with self.subTest(type(msg).__name__):
                self.assertTrue(self.render(msg).startswith(expected), self.render(msg))

    async def test_unknown_types_fall_back_to_the_closest_ancestor(self) -> None:
        self.assertEqual(self.render(CustomEvent()), "EVENT    CustomEvent")
        self.assertTrue(self.render(CustomMessage()).startswith("MSG      CustomMessage"))

    async def test_logger_prints_one_line_per_message(self) -> None:
        LoggerWorker(self.bus)
        machine = StateMachine(self.bus)
        ModelWorker(self.bus, step_delay=0.01)
        self.run_bus()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            await machine.start()
            await self.bus.publish(AskAgentCommand(query="q"))
            await self.settle()
        lines = out.getvalue().strip().splitlines()
        # Ask, 3x State, Query, 3x CallModel, 2x Thought, Answer
        self.assertEqual(len(lines), 11)
        self.assertIn("STATE    REASONING -> IDLE", lines[-1])


if __name__ == "__main__":
    unittest.main()
