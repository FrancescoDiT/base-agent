from abc import ABC, abstractmethod
from typing import ClassVar

from base_agent.bus.bus_message import AgentCommand, BusMessage, Event
from base_agent.bus.outbox import Outbox


class ActiveWorker(ABC):
    """A worker with its own lifecycle that interacts with the bus on its own initiative, for
    example by reading the keyboard.

    The AgentRuntime calls run(out) once the agent has started, and cancels it at shutdown (put
    cleanup in a finally). `out` publishes Events and AgentCommands: an active worker may ask the
    agent (whose current state decides) but never give orders to other workers. If run() raises,
    the runtime reports the failure as an ErrorMessage and stops the agent.
    """

    publishes: ClassVar[tuple[type[BusMessage], ...]] = (AgentCommand, Event)

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        for kind in cls.publishes:
            if not issubclass(kind, AgentCommand | Event):
                raise TypeError(
                    f"{cls.__qualname__}.publishes may list only AgentCommands and Events, not {kind.__name__}"
                )

    @abstractmethod
    async def run(self, out: Outbox) -> None:
        """The worker's lifecycle: return when there is nothing left to produce."""
