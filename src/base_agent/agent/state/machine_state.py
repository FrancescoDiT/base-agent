from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from base_agent.bus.bus_message import BusMessage, StateTransition

if TYPE_CHECKING:
    from base_agent.agent.agent import StateMachine


class MachineState(ABC):
    name: str = "UNKNOWN"
    # Id of the turn this state belongs to. Only states that own a turn set it: it is what
    # lets the StateMachine tell "a failure of the current turn" from unrelated errors.
    request_id: str | None = None

    def __init__(self, context: "StateMachine") -> None:
        self.context = context
        # the single chat history of the process, shared by reference
        self.conversation = context.conversation

    async def on_enter(self, previous: str | None) -> None:
        """Executed when entering the state: publishes the StateTransition that makes the
        agent trajectory readable. Subclasses that override it must call super() first, so
        that the StateTransition always precedes whatever the state publishes afterwards."""
        await self.context.publish(StateTransition(from_state=previous, to_state=self.name))

    async def on_exit(self) -> None:
        """Optional: executed when leaving the state."""

    @abstractmethod
    async def handle_event(self, msg: BusMessage) -> None:
        """Handle the message according to the current state."""
