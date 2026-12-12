"""Unit tests of the ModelWorker against a local server that speaks the Chat Completions wire format."""

import asyncio
import unittest
from types import SimpleNamespace
from typing import cast

from openai import AsyncOpenAI

from base_agent.agent import ChatMessage
from base_agent.agent.messages import AnswerGenerated, CallModelCommand, Trajectory
from base_agent.bus import ErrorMessage
from base_agent.runtime import attach
from base_agent.workers.react.llm.model_adapter import (
    MAX_COMPLETION_TOKENS,
    MODEL,
    EmptyAnswerError,
    ModelCallError,
    ModelTimeoutError,
    ModelWorker,
)
from tests.fake_openai import API_KEY, NULL, USAGE, FakeOpenAIServer
from tests.support import BusTestCase

SYSTEM = ChatMessage("system", "Be brief.")


def command(*messages: ChatMessage, request_id: str = "r1") -> CallModelCommand:
    messages = messages or (SYSTEM, ChatMessage("user", "ciao"))
    return CallModelCommand(query=messages[-1].content, request_id=request_id, messages=messages)


class ModelTestCase(BusTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.server = FakeOpenAIServer()
        self.addCleanup(self.server.close)
        self.client = self.server.client()
        self.addAsyncCleanup(self.client.close)
        self.run_bus()

    def attach_model(self, client: AsyncOpenAI | None = None, **options: float | str) -> None:
        attach(self.bus, ModelWorker(client or self.client, **options))  # ty: ignore[invalid-argument-type]

    async def call(self, cmd: CallModelCommand | None = None) -> None:
        await self.bus.publish(cmd or command())
        await self.settle()

    def error(self) -> ErrorMessage:
        (error,) = self.of(ErrorMessage)
        return error


class RequestTests(ModelTestCase):
    async def test_the_request_follows_the_chat_completions_standard(self) -> None:
        self.attach_model()
        await self.call()
        (body,) = self.server.requests
        self.assertEqual(body["model"], MODEL)
        self.assertEqual(body["max_completion_tokens"], MAX_COMPLETION_TOKENS)
        self.assertEqual(
            body["messages"], [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "ciao"}]
        )
        self.assertEqual(self.server.authorizations, [f"Bearer {API_KEY}"])

    async def test_the_whole_snapshot_is_sent_in_order(self) -> None:
        self.attach_model()
        history = (SYSTEM, ChatMessage("user", "a"), ChatMessage("assistant", "b"), ChatMessage("user", "c"))
        await self.call(command(*history))
        self.assertEqual(
            [(m["role"], m["content"]) for m in self.server.requests[0]["messages"]],
            [(m.role, m.content) for m in history],
        )

    async def test_model_and_limit_are_configurable(self) -> None:
        self.attach_model(model="other-model", max_completion_tokens=7)
        await self.call()
        self.assertEqual(self.server.requests[0]["model"], "other-model")
        self.assertEqual(self.server.requests[0]["max_completion_tokens"], 7)

    def test_limits_must_be_positive(self) -> None:
        client = cast(AsyncOpenAI, object())
        for options in ({"max_completion_tokens": 0}, {"call_timeout": 0}):
            with self.subTest(**options), self.assertRaises(ValueError):
                ModelWorker(client, **options)  # ty: ignore[invalid-argument-type]


class AnswerTests(ModelTestCase):
    async def test_the_answer_is_the_assistant_content_of_the_turn(self) -> None:
        self.attach_model()
        await self.call(command(request_id="turn-7"))
        (answer,) = self.of(AnswerGenerated)
        self.assertEqual(answer.answer, "Echo: ciao")
        self.assertEqual(answer.request_id, "turn-7")
        self.assertEqual(self.of(ErrorMessage), [])

    async def test_an_answer_without_text_fails_the_turn(self) -> None:
        self.attach_model()
        for content in ("", "  \n", NULL):
            with self.subTest(content=content):
                self.seen.clear()
                self.server.content = content
                await self.call()
                self.assertIsInstance(self.error().error, EmptyAnswerError)
                self.assertEqual(self.error().request_id, "r1")  # the failure ends the turn
                self.assertEqual(self.of(AnswerGenerated), [])

    async def test_a_reply_without_choices_fails_the_turn(self) -> None:
        self.attach_model()
        self.server.choices = []
        await self.call()
        self.assertIsInstance(self.error().error, EmptyAnswerError)


class TrajectoryTests(ModelTestCase):
    async def test_one_trajectory_per_call_with_usage_cost_and_finish_reason(self) -> None:
        self.attach_model()
        self.server.extra = {"cost_usd": 0.0001}
        self.server.finish_reason = "length"
        await self.call()
        (step,) = self.of(Trajectory)
        self.assertEqual(step.request_id, "r1")
        self.assertEqual(step.step, 1)
        self.assertEqual(step.model, MODEL)
        self.assertEqual(step.sent_messages, 2)
        self.assertEqual(step.finish_reason, "length")
        self.assertEqual(step.prompt_tokens, USAGE["prompt_tokens"])
        self.assertEqual(step.cached_tokens, 0)
        self.assertEqual(step.completion_tokens, USAGE["completion_tokens"])
        self.assertEqual(step.cost_usd, 0.0001)
        self.assertGreaterEqual(step.latency_s, 0)

    async def test_the_trajectory_precedes_the_answer(self) -> None:
        self.attach_model()
        await self.call()
        kinds = [type(m) for m in self.seen if isinstance(m, Trajectory | AnswerGenerated)]
        self.assertEqual(kinds, [Trajectory, AnswerGenerated])

    async def test_a_call_with_an_empty_answer_is_still_traced(self) -> None:
        self.attach_model()
        self.server.content = ""
        await self.call()
        self.assertEqual(len(self.of(Trajectory)), 1)

    async def test_missing_usage_and_cost_become_none(self) -> None:
        self.attach_model()
        self.server.usage = None
        await self.call()
        (step,) = self.of(Trajectory)
        self.assertIsNone(step.prompt_tokens)
        self.assertIsNone(step.cached_tokens)
        self.assertIsNone(step.completion_tokens)
        self.assertIsNone(step.cost_usd)

    async def test_a_cost_that_is_not_a_finite_number_is_ignored(self) -> None:
        self.attach_model()
        for cost in ("0.1", True, None, [1]):
            with self.subTest(cost=cost):
                self.seen.clear()
                self.server.extra = {"cost_usd": cost}
                await self.call()
                self.assertIsNone(self.of(Trajectory)[0].cost_usd)


class FailureTests(ModelTestCase):
    async def test_an_http_error_becomes_a_model_call_error_of_the_turn(self) -> None:
        self.attach_model()
        self.server.status = 500
        await self.call()
        error = self.error()
        self.assertIsInstance(error.error, ModelCallError)
        self.assertEqual(cast(ModelCallError, error.error).status, 500)
        self.assertIn("model down", str(error.error))
        self.assertEqual(error.request_id, "r1")
        self.assertEqual(self.of(Trajectory), [])

    async def test_the_error_does_not_carry_the_sdk_exception(self) -> None:
        # the SDK exception references the request, Authorization header included
        self.attach_model()
        self.server.status = 401
        await self.call()
        exc = self.error().error
        self.assertIsNone(exc.__cause__)
        self.assertIsNone(exc.__context__)
        self.assertNotIn(API_KEY, repr(vars(exc)))

    async def test_a_connection_failure_becomes_a_model_call_error(self) -> None:
        self.server.close()  # nothing listens any more
        self.attach_model()
        await self.call()
        error = self.error()
        self.assertIsInstance(error.error, ModelCallError)
        self.assertIsNone(cast(ModelCallError, error.error).status)

    async def test_a_model_that_never_replies_times_out(self) -> None:
        self.attach_model(call_timeout=0.1)
        self.server.gate.clear()  # the server holds the reply
        await self.call()
        error = self.error()
        self.assertIsInstance(error.error, ModelTimeoutError)
        self.assertEqual(str(error.error), "no reply within 0.1s")
        self.assertEqual(error.request_id, "r1")

    async def test_a_timeout_raised_by_the_client_itself_is_not_disguised(self) -> None:
        async def create(**kwargs: object) -> None:
            raise TimeoutError("from the transport")

        client = cast(AsyncOpenAI, SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
        self.attach_model(client)
        await self.call()
        error = self.error().error
        self.assertIs(type(error), TimeoutError)
        self.assertEqual(str(error), "from the transport")

    async def test_a_cancelled_call_is_not_a_failure(self) -> None:
        self.attach_model()
        self.server.gate.clear()
        await self.bus.publish(command())
        await asyncio.sleep(0.05)
        assert self._bus_task is not None
        self._bus_task.cancel()  # shutdown: the call in flight is cancelled, nothing is reported
        await asyncio.gather(self._bus_task, return_exceptions=True)
        self._bus_task = None
        self.assertEqual(self.of(ErrorMessage), [])


if __name__ == "__main__":
    unittest.main()
