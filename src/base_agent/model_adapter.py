import asyncio

from base_agent.event_bus import AnswerGenerated, CallModelCommand, EventBus


class ModelWorker:
    def __init__(self, bus: EventBus) -> None:
        self._bus = bus
        self._bus.subscribe(CallModelCommand, self._handle_call)

    async def _handle_call(self, cmd: CallModelCommand) -> None:
        try:
            # Temporary stub: replace with the actual model + web search call
            await asyncio.sleep(0.5)
            answer = f"Simulated result for: '{cmd.query}'"
        except Exception as exc:
            # Prevent an error from leaving the StateMachine stuck in REASONING
            answer = f"Error while processing query: {exc}"

        # Once work is done, notify the bus with an EVENT
        await self._bus.publish(AnswerGenerated(answer=answer))
