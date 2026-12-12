import asyncio
import math
import time
from typing import Final, assert_never

import openai
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam

from base_agent.agent.conversation import ChatMessage
from base_agent.agent.messages import AnswerGenerated, CallModelCommand, Trajectory
from base_agent.bus.handlers import on
from base_agent.bus.outbox import Outbox
from base_agent.workers.reactive_worker import ReactiveWorker

MODEL: Final = "gpt-4o-mini"
MAX_COMPLETION_TOKENS: Final = 300
CALL_TIMEOUT_S: Final = 60.0
_MAX_ERROR_CHARS: Final = 300


class ModelTimeoutError(TimeoutError):
    """The model did not reply within the call timeout."""


class EmptyAnswerError(ValueError):
    """The model replied, but with no text."""


class ModelCallError(RuntimeError):
    """The provider rejected or failed the call.

    It carries only the HTTP status and the message, never the SDK exception: that one references
    the HTTP request, Authorization header included, and errors travel to every bus subscriber."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def _to_param(msg: ChatMessage) -> ChatCompletionMessageParam:
    match msg.role:
        case "system":
            return {"role": "system", "content": msg.content}
        case "user":
            return {"role": "user", "content": msg.content}
        case "assistant":
            return {"role": "assistant", "content": msg.content}
        case _:
            assert_never(msg.role)


def _cost(value: object) -> float | None:
    # provider-specific extra field: trusted only when it is a finite number
    if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


class ModelWorker(ReactiveWorker):
    """The model adapter: the one component that talks to the model, through OpenAI Chat
    Completions. It answers the CallModelCommand of the state that owns the turn, sending the
    messages snapshot that command carries.

    No try/except around the work on purpose: when the reaction raises, the bus publishes an
    ErrorMessage carrying the turn's request_id, the turn ends, and the logger prints it."""

    def __init__(
        self,
        client: AsyncOpenAI,
        *,
        model: str = MODEL,
        max_completion_tokens: int = MAX_COMPLETION_TOKENS,
        call_timeout: float = CALL_TIMEOUT_S,
    ) -> None:
        if max_completion_tokens < 1 or call_timeout <= 0:
            raise ValueError("max_completion_tokens and call_timeout must be positive")
        self._client = client
        self._model = model
        self._max_completion_tokens = max_completion_tokens
        self._call_timeout = call_timeout

    @on(CallModelCommand)
    async def _call_model(self, msg: CallModelCommand, out: Outbox) -> None:
        started = time.monotonic()
        response = await self._complete(msg)
        # published before the checks below: a call that returns nothing usable is still traced
        await out.publish(self._trajectory(msg, response, time.monotonic() - started))
        content = response.choices[0].message.content if response.choices else None
        if not content or not content.strip():
            raise EmptyAnswerError("the model returned an empty answer")
        await out.publish(AnswerGenerated(answer=content, request_id=msg.request_id))

    async def _complete(self, msg: CallModelCommand) -> ChatCompletion:
        failure: Exception
        try:
            async with asyncio.timeout(self._call_timeout) as scope:
                return await self._client.chat.completions.create(
                    model=self._model,
                    messages=[_to_param(m) for m in msg.messages],
                    max_completion_tokens=self._max_completion_tokens,
                )
        except TimeoutError:
            if not scope.expired():
                raise  # a timeout from somewhere else, not our deadline
            # a model that never replies would otherwise keep the turn open until the turn timeout
            failure = ModelTimeoutError(f"no reply within {self._call_timeout}s")
        except openai.APIStatusError as exc:
            detail = exc.message[:_MAX_ERROR_CHARS]
            failure = ModelCallError(f"HTTP {exc.status_code}: {detail}", status=exc.status_code)
        except openai.APIError as exc:
            failure = ModelCallError(f"{type(exc).__name__}: {exc.message[:_MAX_ERROR_CHARS]}")
        # raised outside the except blocks, so it does not chain (and keep alive) the SDK exception
        raise failure

    def _trajectory(self, msg: CallModelCommand, response: ChatCompletion, latency_s: float) -> Trajectory:
        usage = response.usage
        details = usage.prompt_tokens_details if usage is not None else None
        return Trajectory(
            request_id=msg.request_id,
            step=1,  # one model call per turn
            model=response.model,  # what the API actually served
            sent_messages=len(msg.messages),
            latency_s=latency_s,
            finish_reason=response.choices[0].finish_reason if response.choices else None,
            prompt_tokens=usage.prompt_tokens if usage is not None else None,
            cached_tokens=details.cached_tokens if details is not None else None,
            completion_tokens=usage.completion_tokens if usage is not None else None,
            cost_usd=_cost((response.model_extra or {}).get("cost_usd")),
        )
