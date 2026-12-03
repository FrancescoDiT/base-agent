import asyncio
import sys
from collections.abc import Awaitable, Callable
from itertools import count
from typing import Any

from base_agent.bus.bus_message import BusMessage, Command, ErrorMessage

type Handler[M: BusMessage] = Callable[[M], Awaitable[None]]


class EventBus:
    def __init__(self) -> None:
        # Allows higher-priority messages (lower integer) to be processed first
        self._queue: asyncio.PriorityQueue[tuple[int, int, BusMessage]] = asyncio.PriorityQueue()
        # What each subscriber asked for. A dict is used as an ordered set: subscribing the
        # same handler to the same type twice is a no-op, so duplicates cannot exist.
        self._subscribers: dict[type[BusMessage], dict[Handler[Any], None]] = {}
        # Handlers to run for a concrete message type (MRO already walked, duplicates already
        # removed). At most one entry per message class, so it is bounded by the number of
        # message types, not by traffic. Cleared by every subscribe.
        self._routes: dict[type[BusMessage], tuple[Handler[Any], ...]] = {}
        self._seq = count()
        self._tasks: set[asyncio.Task[None]] = set()

    # mainly used during component initialization
    def subscribe[M: BusMessage](self, msg_type: type[M], handler: Handler[M]) -> None:
        self._subscribers.setdefault(msg_type, {})[handler] = None
        self._routes.clear()

    # used by components to submit messages to the event bus, but writes instantly on queue
    def publish_nowait(self, msg: BusMessage) -> None:
        self._queue.put_nowait((msg.priority, next(self._seq), msg))

    # used by components to submit messages to the event bus
    async def publish(self, msg: BusMessage) -> None:
        await self._queue.put((msg.priority, next(self._seq), msg))

    async def join(self) -> None:
        await self._queue.join()

    # A subscriber of Event or BusMessage must also receive the subclasses, so the lookup
    # walks the MRO of the concrete type. A handler subscribed at several levels of the same
    # hierarchy is returned (and therefore called) once. A tuple is returned so that a
    # subscribe happening while a message is dispatched cannot alter a dispatch in progress.
    def _handlers_for(self, msg_type: type[BusMessage]) -> tuple[Handler[Any], ...]:
        routes = self._routes.get(msg_type)
        if routes is None:
            unique: dict[Handler[Any], None] = {}
            for cls in msg_type.__mro__:
                if issubclass(cls, BusMessage) and cls in self._subscribers:
                    unique.update(self._subscribers[cls])
            routes = self._routes[msg_type] = tuple(unique)
        return routes

    # dispatches a message to all subscribers
    async def _dispatch(self, msg: BusMessage) -> None:
        try:
            handlers = self._handlers_for(type(msg))
            if handlers:
                results = await asyncio.gather(
                    *(handler(msg) for handler in handlers),
                    return_exceptions=True,
                )
                for handler, result in zip(handlers, results, strict=True):
                    # CancelledError is a BaseException: cancellations are not failures
                    if isinstance(result, Exception):
                        self._report_failure(handler, msg, result)
        finally:
            # runs after _report_failure: the ErrorMessage is already counted by join()
            self._queue.task_done()



    # Every handler failure becomes an ErrorMessage on the bus, so components never need
    # their own try/except just to make a failure visible.
    #TODO better look at it
    def _report_failure(self, handler: Handler[Any], msg: BusMessage, exc: Exception) -> None:
        source = getattr(handler, "__qualname__", repr(handler))
        if isinstance(msg, ErrorMessage):
            # A subscriber of ErrorMessage failed: republishing would loop forever, so this
            # is the one failure that cannot travel on the bus.
            print(f"[EVENT_BUS] {source} failed while handling an ErrorMessage: {exc!r}", file=sys.stderr)
            return
        self.publish_nowait(
            ErrorMessage(
                source=source,
                error=exc,
                trigger=type(msg),
                # Only a failed Command means "the work of this turn failed". A failing
                # observer of an Event (e.g. the logger) must not abort the turn.
                request_id=getattr(msg, "request_id", None) if isinstance(msg, Command) else None,
            )
        )

    def _on_task_done(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (exc := task.exception()) is not None:
            # a bug of the bus itself cannot be reported through the bus
            print(f"[EVENT_BUS] Unexpected error in dispatch task: {exc!r}", file=sys.stderr)

    async def run(self) -> None:
        try:
            while True:
                _, _, msg = await self._queue.get()
                task = asyncio.create_task(self._dispatch(msg))
                self._tasks.add(task)
                task.add_done_callback(self._on_task_done)
        except asyncio.CancelledError:
            for task in list(self._tasks):
                task.cancel()
            if self._tasks:
                await asyncio.gather(*self._tasks, return_exceptions=True)
            raise
