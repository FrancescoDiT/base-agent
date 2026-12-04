"""Behavioural tests for the shared conversation: one chat history, created by main() and shared
by reference with every state of the StateMachine."""

import asyncio
import unittest

from base_agent.agent.agent import StateMachine
from base_agent.agent.conversation import SYSTEM_PROMPT, Conversation, new_conversation
from base_agent.agent.state import IdleState, ReasoningState
from base_agent.bus.bus_message import AnswerGenerated, AskAgentCommand, CallModelCommand
from base_agent.bus.event_bus import EventBus

TIMEOUT = 5.0
SYSTEM = {"role": "system", "content": SYSTEM_PROMPT}


def user(content: str) -> dict[str, str]:
    return {"role": "user", "content": content}


def assistant(content: str) -> dict[str, str]:
    return {"role": "assistant", "content": content}


class ConversationTests(unittest.TestCase):
    def test_new_conversation_holds_only_the_system_prompt(self) -> None:
        self.assertEqual(SYSTEM_PROMPT, "You are a helpful assistant.")
        self.assertEqual(new_conversation(), {"messages": [SYSTEM]})

    def test_every_call_returns_a_fresh_history(self) -> None:
        a, b = new_conversation(), new_conversation()
        a["messages"].append({"role": "user", "content": "x"})
        self.assertEqual(b, {"messages": [SYSTEM]})


class ConversationFlowTests(unittest.IsolatedAsyncioTestCase):
    """The model is a bus handler that echoes the query: only the history handling is under test."""

    async def asyncSetUp(self) -> None:
        self.bus = EventBus()
        self.calls: list[CallModelCommand] = []
        self.delay = 0.0
        self.bus.subscribe(CallModelCommand, self._fake_model)
        self.conversation: Conversation = new_conversation()
        self.machine = StateMachine(self.bus, self.conversation)
        self.bus_task = asyncio.create_task(self.bus.run())
        await self.machine.start()

    async def asyncTearDown(self) -> None:
        self.bus_task.cancel()
        await asyncio.gather(self.bus_task, return_exceptions=True)

    async def _fake_model(self, msg: CallModelCommand) -> None:
        self.calls.append(msg)
        await asyncio.sleep(self.delay)
        if msg.query == "fail":
            raise RuntimeError("model down")  # the bus reports it with the turn's request_id
        await self.bus.publish(AnswerGenerated(answer=f"Echo: {msg.query}", request_id=msg.request_id))

    async def ask(self, query: str) -> None:
        await self.bus.publish(AskAgentCommand(query=query))
        await asyncio.wait_for(self.bus.join(), TIMEOUT)

    async def test_every_state_holds_the_conversation_created_in_main(self) -> None:
        self.assertIs(self.machine.conversation, self.conversation)
        self.assertIs(IdleState(self.machine).conversation, self.conversation)
        self.assertIs(ReasoningState(self.machine, query="q").conversation, self.conversation)

    async def test_a_turn_appends_the_question_and_the_answer(self) -> None:
        await self.ask("ciao")
        self.assertEqual(self.conversation["messages"], [SYSTEM, user("ciao"), assistant("Echo: ciao")])

    async def test_the_second_turn_sends_the_whole_history(self) -> None:
        await self.ask("first")
        await self.ask("second")
        self.assertEqual(
            list(self.calls[1].messages),
            [SYSTEM, user("first"), assistant("Echo: first"), user("second")],
        )

    async def test_the_prefix_sent_to_the_model_never_changes(self) -> None:
        for q in ("a", "b", "c"):
            await self.ask(q)
        sent = [list(c.messages) for c in self.calls]
        for earlier, later in zip(sent, sent[1:]):
            self.assertEqual(later[: len(earlier)], earlier)  # append-only: a cacheable prefix

    async def test_the_command_carries_a_snapshot_not_the_live_list(self) -> None:
        await self.ask("q")
        (call,) = self.calls
        self.assertIsInstance(call.messages, tuple)
        self.assertEqual(call.messages, (SYSTEM, user("q")))  # the answer appended later is not in it

    async def test_a_failed_turn_leaves_the_history_untouched(self) -> None:
        await self.ask("fail")
        self.assertEqual(self.machine.state_name, "IDLE")
        self.assertEqual(self.conversation["messages"], [SYSTEM])
        await self.ask("next")
        self.assertEqual(list(self.calls[-1].messages), [SYSTEM, user("next")])

    async def test_a_query_rejected_while_busy_is_not_recorded(self) -> None:
        self.delay = 0.3
        await self.bus.publish(AskAgentCommand(query="first"))
        await self.bus.publish(AskAgentCommand(query="second"))
        await asyncio.wait_for(self.bus.join(), TIMEOUT)
        self.assertEqual(self.conversation["messages"], [SYSTEM, user("first"), assistant("Echo: first")])

    async def test_a_stale_answer_is_not_recorded(self) -> None:
        self.delay = 0.3
        await self.bus.publish(AskAgentCommand(query="q"))
        await self.bus.publish(AnswerGenerated(answer="late", request_id="stale"))
        await asyncio.wait_for(self.bus.join(), TIMEOUT)
        self.assertEqual(self.conversation["messages"], [SYSTEM, user("q"), assistant("Echo: q")])


if __name__ == "__main__":
    unittest.main()
