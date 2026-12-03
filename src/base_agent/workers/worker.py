#Worker Contract
from abc import ABC, abstractmethod
from base_agent.bus.bus_message import BusMessage
from base_agent.bus.event_bus import EventBus

class Worker[T: BusMessage](ABC):
    #in concrete impl you need to use self._bus.subscribe to subscribe the worker to each topic
    def __init__(self, bus: EventBus) -> None:
        self._bus = bus

    #subscription handler
    @abstractmethod
    async def _handle(self, msg: T) -> None:
        pass


