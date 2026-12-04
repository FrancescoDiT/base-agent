import asyncio
import time
from typing import Final

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

from base_agent.bus.bus_message import AnswerGenerated, CallModelCommand, Trajectory
from base_agent.bus.event_bus import EventBus
from base_agent.workers.worker import Worker

MODEL: Final = "gpt-4o-mini"
MAX_COMPLETION_TOKENS: Final = 300


class ModelTimeoutError(TimeoutError):
    """The model did not reply within the per-call timeout."""


class EmptyAnswerError(ValueError):
    """The model replied, but with no text."""


# The model adapter of the architecture: the one component that talks to the model, through
# OpenAI Chat Completions. It stays passive: it only answers the CallModelCommand of the state
# that owns the turn, sending the messages snapshot that command carries.
class ModelWorker(Worker[CallModelCommand]):
    def __init__(
        self,
        bus: EventBus,
        client: AsyncOpenAI,
        *,
        model: str = MODEL,
        max_completion_tokens: int = MAX_COMPLETION_TOKENS,
        call_timeout: float = 60.0,
    ) -> None:
        super().__init__(bus)
        self._client = client
        self._model = model
        self._max_completion_tokens = max_completion_tokens
        self._call_timeout = call_timeout
        self._bus.subscribe(CallModelCommand, self._handle)

    # No try/except here on purpose: when this handler raises, the bus publishes an
    # ErrorMessage carrying the request_id of the failed command (it is a Command), the
    # StateMachine leaves REASONING because of it, and the logger prints it.
    async def _handle(self, msg: CallModelCommand) -> None:
        started = time.monotonic()
        try:
            async with asyncio.timeout(self._call_timeout) as scope:
                response = await self._complete(msg)
        except TimeoutError:
            if not scope.expired():
                raise  # a timeout of the model client itself, not ours
            # a model that never replies would leave the turn in REASONING forever
            raise ModelTimeoutError(f"no reply within {self._call_timeout}s") from None

        # published before the empty-answer check: a call that returns nothing is still traced
        await self._bus.publish(self._trajectory(msg, response, time.monotonic() - started))

        content = response.choices[0].message.content
        if not content or not content.strip():
            raise EmptyAnswerError("the model returned an empty answer")

        # Once work is done, notify the bus with an EVENT
        await self._bus.publish(AnswerGenerated(answer=content, request_id=msg.request_id))

    async def _complete(self, msg: CallModelCommand) -> ChatCompletion:
        return await self._client.chat.completions.create(
            model=self._model,
            messages=list(msg.messages),
            max_completion_tokens=self._max_completion_tokens,
        )

    def _trajectory(self, msg: CallModelCommand, response: ChatCompletion, latency_s: float) -> Trajectory:
        usage = response.usage
        details = usage.prompt_tokens_details if usage is not None else None
        return Trajectory(
            request_id=msg.request_id,
            step=1,  # one model call per turn for now
            model=response.model,  # what the API actually served
            sent_messages=len(msg.messages),
            latency_s=latency_s,
            prompt_tokens=usage.prompt_tokens if usage is not None else None,
            cached_tokens=details.cached_tokens if details is not None else None,
            completion_tokens=usage.completion_tokens if usage is not None else None,
            cost_usd=(response.model_extra or {}).get("cost_usd"),
        )
