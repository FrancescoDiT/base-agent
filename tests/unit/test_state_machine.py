"""Unit tests of the StateMachine and of the chat agent's states, with an in-memory model."""

import asyncio
import itertools
import unittest
from dataclasses import dataclass

from base_agent.agent import (
    ChatMessage,
    CommandNotAllowedError,
    Conversation,
    QuestionRejectedError,
    StateMachine,
    TurnTimeoutError,
)
from base_agent.agent.conversation import SYSTEM_PROMPT
from base_agent.agent.messages import AnswerGenerated, AskAgentCommand, CallModelCommand, QuerySubmitted
from base_agent.agent.state import IdleState, MachineState, ReasoningState
from base_agent.bus import AgentCommand, ErrorMessage, on
from base_agent.runtime import attach
from tests.support import BusTestCase, EchoModel, until

SYSTEM = ChatMessage("system", SYSTEM_PROMPT)


def user(content: str) -> ChatMessage:
    return ChatMessage("user", content)


def assistant(content: str) -> ChatMessage:
    return ChatMessage("assistant", content)


@dataclass(frozen=True, slots=True)
class Shutdown(AgentCommand):
    """An AgentCommand that no state of the chat agent accepts."""


class FullConversation(Conversation):
    def record_turn(self, question: str, answer: str) -> None:
        raise RuntimeError("history is full")


class AgentTestCase(BusTestCase):
    """A running bus with an in-memory model attached; agents are created by each test."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.model = EchoModel()
        attach(self.bus, self.model)
        self.run_bus()

    async def ask(self, query: str) -> None:
        await self.bus.publish(AskAgentCommand(query=query))
        await self.settle()

    async def ask_and_hold(self, query: str) -> str:
        """Start a turn and hold the model's reply: returns the turn's request_id."""
        self.model.gate.clear()
        await self.bus.publish(AskAgentCommand(query=query))
        await until(lambda: self.model.calls)
        return self.model.calls[-1].request_id

    async def release(self) -> None:
        self.model.gate.set()
        await self.settle()

    async def quiet(self) -> None:
        """Let the bus process what is queued while a model call is held (join() would wait for it)."""
        await asyncio.sleep(0.05)


class ChatAgentTestCase(AgentTestCase):
    """The chat agent (IdleState <-> ReasoningState), started."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.conversation = Conversation()
        self.agent = self.machine(self.conversation)
        await self.agent.start()


class TurnTests(ChatAgentTestCase):
    async def test_a_turn_goes_idle_reasoning_idle(self) -> None:
        await self.ask("q")
        self.assertEqual(self.transitions(), [(None, "IDLE"), ("IDLE", "REASONING"), ("REASONING", "IDLE")])
        self.assertEqual(self.agent.state_name, "IDLE")
        self.assertEqual(self.of(ErrorMessage), [])

    async def test_the_transition_precedes_what_the_new_state_publishes(self) -> None:
        await self.ask("q")
        order = [type(m).__name__ for m in self.seen]
        into_reasoning = order.index("StateTransition", 1)
        self.assertLess(into_reasoning, order.index("QuerySubmitted"))
        self.assertLess(order.index("QuerySubmitted"), order.index("CallModelCommand"))

    async def test_every_message_of_a_turn_shares_one_request_id(self) -> None:
        await self.ask("q")
        (submitted,) = self.of(QuerySubmitted)
        (call,) = self.of(CallModelCommand)
        (answer,) = self.of(AnswerGenerated)
        self.assertEqual(call.request_id, submitted.request_id)
        self.assertEqual(answer.request_id, submitted.request_id)

    async def test_sequential_turns_get_fresh_request_ids(self) -> None:
        for q in ("a", "b", "c"):
            await self.ask(q)
        answers = self.of(AnswerGenerated)
        self.assertEqual([a.answer for a in answers], ["Echo: a", "Echo: b", "Echo: c"])
        self.assertEqual(len({a.request_id for a in answers}), 3)

    async def test_start_is_idempotent(self) -> None:
        await self.agent.start()
        await self.settle()
        self.assertEqual(self.transitions(), [(None, "IDLE")])


class StartTests(AgentTestCase):
    async def test_a_message_before_start_enters_the_initial_state_once(self) -> None:
        agent = self.machine()
        await self.ask("early")  # reaches the machine before start()
        await agent.start()
        await self.settle()
        self.assertEqual(self.transitions(), [(None, "IDLE"), ("IDLE", "REASONING"), ("REASONING", "IDLE")])
        self.assertEqual([a.answer for a in self.of(AnswerGenerated)], ["Echo: early"])


class GatingTests(ChatAgentTestCase):
    async def test_a_query_while_reasoning_is_rejected_without_ending_the_turn(self) -> None:
        await self.ask_and_hold("first")
        await self.bus.publish(AskAgentCommand(query="second"))
        await until(lambda: self.of(ErrorMessage))
        self.assertEqual(self.agent.state_name, "REASONING")
        await self.release()
        (rejected,) = self.of(ErrorMessage)
        self.assertIsInstance(rejected.error, CommandNotAllowedError)
        self.assertEqual(str(rejected.error), "AskAgentCommand is not allowed in state REASONING")
        self.assertIs(rejected.trigger, AskAgentCommand)
        self.assertIsNone(rejected.request_id)  # it does not belong to the running turn
        self.assertEqual([a.answer for a in self.of(AnswerGenerated)], ["Echo: first"])
        self.assertEqual(self.agent.state_name, "IDLE")

    async def test_an_agent_command_without_a_handler_is_rejected(self) -> None:
        await self.bus.publish(Shutdown())
        await self.settle()
        (rejected,) = self.of(ErrorMessage)
        self.assertIsInstance(rejected.error, CommandNotAllowedError)
        self.assertIs(rejected.trigger, Shutdown)
        self.assertEqual(self.agent.state_name, "IDLE")

    async def test_a_stale_answer_does_not_close_the_current_turn(self) -> None:
        request_id = await self.ask_and_hold("q")
        await self.bus.publish(AnswerGenerated(answer="late", request_id="stale"))
        await self.quiet()
        self.assertEqual(self.agent.state_name, "REASONING")
        await self.release()
        self.assertEqual(self.agent.state_name, "IDLE")
        self.assertEqual(self.conversation.messages[-1], assistant("Echo: q"))
        self.assertEqual(self.of(AnswerGenerated)[-1].request_id, request_id)

    async def test_errors_of_other_turns_do_not_close_the_turn(self) -> None:
        await self.ask_and_hold("q")
        await self.bus.publish(ErrorMessage(source="x", error=RuntimeError("other turn"), request_id="not-ours"))
        await self.bus.publish(ErrorMessage(source="y", error=RuntimeError("no turn")))
        await self.quiet()
        self.assertEqual(self.agent.state_name, "REASONING")
        await self.release()
        self.assertEqual(len(self.of(AnswerGenerated)), 1)

    async def test_an_observer_failure_does_not_end_the_turn(self) -> None:
        async def broken_observer(msg: QuerySubmitted) -> None:
            raise RuntimeError("observer down")

        self.bus.subscribe(QuerySubmitted, broken_observer)
        await self.ask_and_hold("q")
        await until(lambda: self.of(ErrorMessage))
        self.assertIsNone(self.of(ErrorMessage)[0].request_id)
        self.assertEqual(self.agent.state_name, "REASONING")
        await self.release()
        self.assertEqual(len(self.of(AnswerGenerated)), 1)


class QuestionLimitTests(AgentTestCase):
    async def test_an_overlong_question_is_rejected_and_the_agent_stays_idle(self) -> None:
        agent = self.machine(Conversation(max_question_chars=5))
        await agent.start()
        await self.ask("too long")
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, QuestionRejectedError)
        self.assertEqual(str(error.error), "the question is 8 characters long, the limit is 5")
        self.assertIsNone(error.request_id)
        self.assertEqual(agent.state_name, "IDLE")
        self.assertEqual(self.model.calls, [])

    async def test_a_blank_question_is_rejected(self) -> None:
        agent = self.machine()
        await agent.start()
        await self.ask("   ")
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, QuestionRejectedError)
        self.assertEqual(self.model.calls, [])


class FailureTests(ChatAgentTestCase):
    async def test_a_model_failure_ends_the_turn_and_the_agent_stays_usable(self) -> None:
        await self.ask("fail")
        (error,) = self.of(ErrorMessage)
        self.assertEqual(str(error.error), "model down")
        self.assertEqual(error.request_id, self.model.calls[0].request_id)
        self.assertEqual(self.agent.state_name, "IDLE")
        self.assertEqual(self.conversation.messages, (SYSTEM,))  # a failed turn leaves no trace
        await self.ask("next")
        self.assertEqual(self.model.calls[-1].messages, (SYSTEM, user("next")))
        self.assertEqual(self.agent.state_name, "IDLE")


class StateFailureTests(AgentTestCase):
    async def test_a_failure_inside_a_turn_state_is_reported_once_by_the_machine(self) -> None:
        agent = self.machine(FullConversation())
        await agent.start()
        await self.ask("q")
        (error,) = self.of(ErrorMessage)
        self.assertEqual(str(error.error), "history is full")
        self.assertEqual(error.source, "StateMachine REASONING")
        self.assertIs(error.trigger, AnswerGenerated)
        self.assertEqual(error.request_id, self.model.calls[0].request_id)
        self.assertEqual(agent.state_name, "IDLE")
        self.assertEqual(self.transitions()[-1], ("REASONING", "IDLE"))

    async def test_a_failing_on_enter_falls_back_to_the_initial_state(self) -> None:
        class Broken(MachineState):
            name = "BROKEN"

            async def on_enter(self) -> None:
                raise RuntimeError("cannot enter")

        class Door(MachineState):
            name = "DOOR"

            @on(AskAgentCommand)
            async def _open(self, msg: AskAgentCommand) -> MachineState:
                return Broken(self.machine)

        agent = StateMachine(self.bus, Conversation(), initial=Door)
        await agent.start()
        await self.ask("q")
        self.assertEqual(agent.state_name, "DOOR")
        self.assertEqual(self.transitions(), [(None, "DOOR"), ("DOOR", "BROKEN"), ("BROKEN", "DOOR")])
        (error,) = self.of(ErrorMessage)
        self.assertEqual(error.source, "StateMachine DOOR -> BROKEN")
        self.assertEqual(str(error.error), "cannot enter")

    async def test_a_failing_on_exit_falls_back_without_getting_stuck(self) -> None:
        class Sticky(ReasoningState):
            async def on_exit(self) -> None:
                raise RuntimeError("cannot leave")

        class Entry(IdleState):
            @on(AskAgentCommand)
            async def _ask(self, msg: AskAgentCommand) -> MachineState:
                return Sticky(self.machine, query=msg.query)

        agent = StateMachine(self.bus, Conversation(), initial=Entry)
        await agent.start()
        await self.ask("q")
        self.assertEqual(agent.state_name, "IDLE")
        self.assertEqual(self.transitions()[-1], ("REASONING", "IDLE"))
        (error,) = self.of(ErrorMessage)
        self.assertEqual(error.source, "StateMachine REASONING -> IDLE")
        self.assertEqual(error.request_id, self.model.calls[0].request_id)
        await self.ask("again")  # the fresh initial state accepts new queries
        self.assertEqual(len(self.model.calls), 2)

    async def test_a_failure_in_a_state_without_a_turn_is_reported_by_the_bus(self) -> None:
        class Fragile(MachineState):
            name = "FRAGILE"

            @on(AskAgentCommand)
            async def _ask(self, msg: AskAgentCommand) -> None:
                raise RuntimeError("idle failure")

        agent = StateMachine(self.bus, Conversation(), initial=Fragile)
        await agent.start()
        await self.ask("q")
        (error,) = self.of(ErrorMessage)
        self.assertEqual(str(error.error), "idle failure")
        self.assertIs(error.trigger, AskAgentCommand)
        self.assertIsNone(error.request_id)
        self.assertEqual(agent.state_name, "FRAGILE")


class TurnTimeoutTests(AgentTestCase):
    async def test_a_turn_that_outlives_the_timeout_is_ended(self) -> None:
        agent = self.machine(turn_timeout=0.05)
        await agent.start()
        await self.ask_and_hold("q")
        await until(lambda: agent.state_name == "IDLE")
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, TurnTimeoutError)
        self.assertEqual(error.request_id, self.model.calls[0].request_id)
        await self.release()  # the late answer is ignored
        self.assertEqual(agent.conversation.messages, (SYSTEM,))
        self.assertEqual(agent.state_name, "IDLE")

    async def test_the_deadline_is_cancelled_when_the_turn_ends_in_time(self) -> None:
        agent = self.machine(turn_timeout=0.1)
        await agent.start()
        await self.ask("q")
        await asyncio.sleep(0.2)
        await self.settle()
        self.assertEqual(self.of(ErrorMessage), [])

    def test_the_turn_timeout_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            self.machine(turn_timeout=0)


class ConversationFlowTests(ChatAgentTestCase):
    async def test_every_state_reads_the_conversation_of_the_machine(self) -> None:
        self.assertIs(self.agent.conversation, self.conversation)
        self.assertIs(IdleState(self.agent).conversation, self.conversation)
        self.assertIs(ReasoningState(self.agent, query="q").conversation, self.conversation)

    async def test_the_second_turn_sends_the_whole_history(self) -> None:
        await self.ask("first")
        await self.ask("second")
        self.assertEqual(
            self.model.calls[1].messages, (SYSTEM, user("first"), assistant("Echo: first"), user("second"))
        )

    async def test_the_prefix_sent_to_the_model_never_changes(self) -> None:
        for q in ("a", "b", "c"):
            await self.ask(q)
        sent = [call.messages for call in self.model.calls]
        for earlier, later in itertools.pairwise(sent):
            self.assertEqual(later[: len(earlier)], earlier)  # append-only: a cacheable prefix

    async def test_the_command_carries_an_immutable_snapshot(self) -> None:
        await self.ask("q")
        (call,) = self.model.calls
        self.assertIsInstance(call.messages, tuple)
        self.assertEqual(call.messages, (SYSTEM, user("q")))  # the answer recorded later is not in it
        self.assertEqual(len(self.conversation), 3)

    async def test_rejected_queries_and_stale_answers_are_not_recorded(self) -> None:
        await self.ask_and_hold("first")
        await self.bus.publish(AskAgentCommand(query="second"))
        await self.bus.publish(AnswerGenerated(answer="late", request_id="stale"))
        await self.release()
        self.assertEqual(self.conversation.messages, (SYSTEM, user("first"), assistant("Echo: first")))


class StateDeclarationTests(unittest.TestCase):
    def test_the_handlers_of_the_chat_states(self) -> None:
        self.assertEqual(set(IdleState._handlers), {AskAgentCommand})
        self.assertEqual(set(ReasoningState._handlers), {AnswerGenerated, ErrorMessage})

    def test_a_subclass_inherits_handlers_and_can_add_some(self) -> None:
        class Polite(IdleState):
            @on(Shutdown)
            async def _bye(self, msg: Shutdown) -> None:
                return None

        self.assertEqual(set(Polite._handlers), {AskAgentCommand, Shutdown})
        self.assertEqual(set(IdleState._handlers), {AskAgentCommand})  # the base is untouched

    def test_two_handlers_for_one_type_in_one_state_are_refused(self) -> None:
        with self.assertRaisesRegex(TypeError, "handles AskAgentCommand twice"):

            class Confused(MachineState):
                name = "CONFUSED"

                @on(AskAgentCommand)
                async def _a(self, msg: AskAgentCommand) -> None:
                    return None

                @on(AskAgentCommand)
                async def _b(self, msg: AskAgentCommand) -> None:
                    return None


if __name__ == "__main__":
    unittest.main()
