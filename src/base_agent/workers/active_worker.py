# Active (proactive) worker contract.
# Counterpart of Worker[T]: it does not react to a bus message, it runs its own lifecycle as a
# task next to bus.run() and publishes onto the bus.
from abc import ABC, abstractmethod

from base_agent.bus.event_bus import EventBus


class ActiveWorker(ABC):
    def __init__(self, bus: EventBus) -> None:
        self._bus = bus

    # the worker's own lifecycle: returns when it has nothing left to produce
    @abstractmethod
    async def run(self) -> None:
        pass
