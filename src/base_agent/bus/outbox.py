"""The publish capability handed to a worker instead of the bus."""

from base_agent.bus.bus_message import BusMessage
from base_agent.bus.event_bus import EventBus


class PublishNotAllowedError(TypeError):
    """A worker tried to publish a message kind its contract does not allow."""


class OutboxClosedError(RuntimeError):
    """A worker published through an outbox that is no longer valid."""


class Outbox:
    """Lets a worker publish the message kinds in `allowed`, until it is closed.

    A reactive worker gets a fresh outbox for each message it handles, closed as soon as its
    handler returns; an active worker gets one for its whole run(). Neither ever holds the bus.
    This makes misuse fail loudly; it is not a sandbox (Python has no real privacy)."""

    __slots__ = ("_allowed", "_bus", "_closed", "_owner")

    def __init__(self, bus: EventBus, *, allowed: tuple[type[BusMessage], ...], owner: str) -> None:
        self._bus = bus
        self._allowed = allowed
        self._owner = owner
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    async def publish(self, msg: BusMessage) -> None:
        if self._closed:
            raise OutboxClosedError(
                f"{self._owner} published {type(msg).__name__} outside the handling of the message that summoned it"
            )
        if not isinstance(msg, self._allowed):
            kinds = ", ".join(kind.__name__ for kind in self._allowed)
            raise PublishNotAllowedError(f"{self._owner} may publish only {kinds}, not {type(msg).__name__}")
        await self._bus.publish(msg)

    def close(self) -> None:
        self._closed = True
