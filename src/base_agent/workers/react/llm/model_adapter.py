import asyncio

from base_agent.bus.bus_message import AnswerGenerated, CallModelCommand
from base_agent.bus.event_bus import EventBus
from base_agent.workers.worker import Worker


class ModelTimeoutError(TimeoutError):
    """The model did not reply within the per-call timeout."""


# Concrete model worker (stub).
class ModelWorker(Worker[CallModelCommand]):
    def __init__(self, bus: EventBus, *, step_delay: float = 0.5, call_timeout: float = 10.0) -> None:
        super().__init__(bus)
        self._step_delay = step_delay
        self._call_timeout = call_timeout
        self._bus.subscribe(CallModelCommand, self._handle)

    # No try/except here on purpose: when this handler raises, the bus publishes an
    # ErrorMessage carrying the request_id of the failed command (it is a Command), the
    # StateMachine leaves REASONING because of it, and the logger prints it.
    async def _handle(self, msg: CallModelCommand) -> None:
        try:
            async with asyncio.timeout(self._call_timeout) as scope:
                answer = await self._generate(msg)
        except TimeoutError:
            if not scope.expired():
                raise  # a timeout of the model client itself, not ours
            # a model that never replies would leave the turn in REASONING forever
            raise ModelTimeoutError(f"no reply within {self._call_timeout}s") from None

        # Once work is done, notify the bus with an EVENT
        await self._bus.publish(AnswerGenerated(answer=answer, request_id=msg.request_id))

    # Temporary stub: replace with the actual model + web search call
    async def _generate(self, msg: CallModelCommand) -> str:
        await asyncio.sleep(self._step_delay)
        return f"Simulated result for: '{msg.query}'"
