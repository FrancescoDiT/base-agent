"""Declarative subscriptions.

`@on(MessageType)` marks an async method as the handler of a message type. Reactive workers and
the states of the state machine use it, so that a class says what it reacts to in exactly one
place and nobody subscribes by hand.
"""

import inspect
from collections.abc import Callable
from typing import Any

from base_agent.bus.bus_message import BusMessage

_TOPICS = "__bus_topics__"


def on[F: Callable[..., Any]](*topics: type[BusMessage]) -> Callable[[F], F]:
    """Mark an async method as the handler of the given message types (and their subclasses)."""
    if not topics:
        raise TypeError("@on needs at least one message type")
    for topic in topics:
        if not (isinstance(topic, type) and issubclass(topic, BusMessage)):
            raise TypeError(f"@on accepts BusMessage subclasses, not {topic!r}")

    def mark(func: F) -> F:
        if not inspect.iscoroutinefunction(func):
            raise TypeError(f"@on handler {getattr(func, '__qualname__', func)!r} must be an async def")
        setattr(func, _TOPICS, (*getattr(func, _TOPICS, ()), *topics))
        return func

    return mark


def handlers_of(cls: type) -> dict[type[BusMessage], str]:
    """Message type -> name of the method of `cls` that handles it.

    Collected along the MRO, so a subclass inherits the handlers of its bases and can replace
    one by handling the same type. Two methods of the same class for one type are a mistake.
    """
    table: dict[type[BusMessage], str] = {}
    for klass in reversed(cls.__mro__):
        own: dict[type[BusMessage], str] = {}
        for name, attr in vars(klass).items():
            for topic in getattr(attr, _TOPICS, ()):
                if topic in own:
                    raise TypeError(f"{klass.__qualname__} handles {topic.__name__} twice: {own[topic]} and {name}")
                own[topic] = name
        table.update(own)
    return table


def resolve(table: dict[type[BusMessage], str], msg_type: type[BusMessage]) -> str | None:
    """The handler for `msg_type`: the one registered for the closest class in its MRO."""
    for cls in msg_type.__mro__:
        if issubclass(cls, BusMessage) and cls in table:
            return table[cls]
    return None
