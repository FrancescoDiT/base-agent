from abc import ABC, abstractmethod
from functools import singledispatchmethod
from typing import TYPE_CHECKING

from base_agent.event_bus import (
    AnswerGenerated,
    AskAgentCommand,
    BusMessage,
    CallModelCommand,
    QuerySubmitted,
)

if TYPE_CHECKING:
    from base_agent.agent import StateMachine


class MachineState(ABC):
    name: str = "UNKNOWN"

    def __init__(self, context: "StateMachine") -> None:
        self.context = context

    async def on_enter(self) -> None:
        """Optional: executed when entering the state."""
        pass

    async def on_exit(self) -> None:
        """Optional: executed when exiting the state."""
        pass

    @abstractmethod
    async def handle_event(self, msg: BusMessage) -> None:
        """Handle the message according to the current state."""
        pass


class IdleState(MachineState):
    name = "IDLE"

    @singledispatchmethod
    async def handle_event(self, msg: BusMessage) -> None:
        # Automatic fallback for any unregistered message
        print(f"[IDLE] Ignored {type(msg).__name__}.")

    @handle_event.register
    async def _(self, msg: AskAgentCommand) -> None:
        print(f"[IDLE] Query received: {msg.query}")
        # Atomic transition to REASONING (prevents race conditions on concurrent queries)
        await self.context.transition_to(ReasoningState(self.context, query=msg.query))


class ReasoningState(MachineState):
    name = "REASONING"

    def __init__(self, context: "StateMachine", query: str) -> None:
        super().__init__(context)
        self.query = query

    async def on_enter(self) -> None:
        # Notify observers that the query was accepted, then invoke the worker
        await self.context.publish(QuerySubmitted(query=self.query))
        await self.context.publish(CallModelCommand(query=self.query))

    @singledispatchmethod
    async def handle_event(self, msg: BusMessage) -> None:
        print(f"[REASONING] Ignored {type(msg).__name__}.")

    @handle_event.register
    async def _(self, msg: AskAgentCommand) -> None:
        print(f"[REASONING] Agent busy, query '{msg.query}' ignored.")

    @handle_event.register
    async def _(self, msg: AnswerGenerated) -> None:
        print("[REASONING] Answer received, returning to IDLE.")
        await self.context.transition_to(IdleState(self.context))
