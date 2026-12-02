import asyncio

from base_agent.event_bus import AnswerGenerated, AskAgentCommand, BusMessage, EventBus
from base_agent.state import IdleState, MachineState


class StateMachine:
    def __init__(self, bus: EventBus) -> None:
        self._bus = bus
        self._lock = asyncio.Lock()
        self._state: MachineState = IdleState(self)
        self._bus.subscribe(AskAgentCommand, self._on_bus_message)
        self._bus.subscribe(AnswerGenerated, self._on_bus_message)

    @property
    def state_name(self) -> str:
        return self._state.name

    async def start(self) -> None:
        async with self._lock:
            await self._state.on_enter()

    async def publish(self, msg: BusMessage) -> None:
        await self._bus.publish(msg)

    async def transition_to(self, new_state: MachineState) -> None:
        await self._state.on_exit()
        self._state = new_state
        await self._state.on_enter()

    async def _on_bus_message(self, msg: BusMessage) -> None:
        # Ensure Run-to-Completion semantics for each processed message
        async with self._lock:
            await self._state.handle_event(msg)
