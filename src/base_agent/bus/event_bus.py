"""The central pub-sub bus: a priority queue, routing by class hierarchy, one dispatch task per
message, and every handler failure turned into an ErrorMessage."""

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from itertools import count
from typing import Any

from base_agent.bus.bus_message import BusMessage, Command, ErrorMessage, TurnCommand

type Handler[M: BusMessage] = Callable[[M], Awaitable[None]]

_log = logging.getLogger(__name__)


class UnroutedCommandError(LookupError):
    """A Command was published, but no handler executes it."""


class HandlerCancelledError(RuntimeError):
    """A handler ended cancelled although the bus was not shutting down."""


@dataclass(frozen=True, slots=True)
class _Route:
    handler: Handler[Any]
    # True when the handler executes the message: it subscribed to a Command subclass. Only an
    # executor's failure can end a turn; an observer (logger, auditor...) never does.
    executes: bool


def _is_async_callable(handler: object) -> bool:
    # a coroutine function, a bound async method, or an object whose __call__ is async
    return inspect.iscoroutinefunction(handler) or (
        callable(handler) and inspect.iscoroutinefunction(type(handler).__call__)
    )


def _name_of(handler: object) -> str:
    return getattr(handler, "__qualname__", None) or repr(handler)


class EventBus:
    """Delivery contract:
    - messages leave the queue by priority, FIFO inside one priority;
    - each message is dispatched in its own task and its handlers run concurrently, so handlers of
      consecutive messages may interleave: a component that needs ordering serialises itself
      (the StateMachine does, with its Run-to-Completion lock);
    - join() returns when every published message has been fully handled, including what the
      handlers published before returning.
    publish/publish_nowait must be called from the event-loop thread."""

    def __init__(self) -> None:
        self._queue: asyncio.PriorityQueue[tuple[int, int, BusMessage]] = asyncio.PriorityQueue()
        # What each subscriber asked for. A dict is used as an ordered set: subscribing the same
        # handler to the same type twice is a no-op.
        self._subscribers: dict[type[BusMessage], dict[Handler[Any], None]] = {}
        # Routes for a concrete message type (MRO already walked, duplicates already removed).
        # At most one entry per message class. Cleared by every (un)subscribe.
        self._routes: dict[type[BusMessage], tuple[_Route, ...]] = {}
        self._seq = count()
        self._tasks: set[asyncio.Task[None]] = set()
        self._running = False

    def subscribe[M: BusMessage](self, msg_type: type[M], handler: Handler[M]) -> None:
        """Deliver every message of `msg_type` (subclasses included) to `handler`."""
        if not (isinstance(msg_type, type) and issubclass(msg_type, BusMessage)):
            raise TypeError(f"can only subscribe to BusMessage subclasses, not {msg_type!r}")
        if not _is_async_callable(handler):
            raise TypeError(f"handler {_name_of(handler)} must be an async callable")
        self._subscribers.setdefault(msg_type, {})[handler] = None
        self._routes.clear()

    def unsubscribe[M: BusMessage](self, msg_type: type[M], handler: Handler[M]) -> None:
        handlers = self._subscribers.get(msg_type, {})
        handlers.pop(handler, None)
        if not handlers:
            self._subscribers.pop(msg_type, None)
        self._routes.clear()

    async def publish(self, msg: BusMessage) -> None:
        await self._queue.put((msg.priority, next(self._seq), msg))

    def publish_nowait(self, msg: BusMessage) -> None:
        """For callers that cannot await, such as error reporting and timer callbacks."""
        self._queue.put_nowait((msg.priority, next(self._seq), msg))

    async def join(self) -> None:
        """Wait until the bus is idle. Never call it from a handler: it would wait for itself."""
        await self._queue.join()

    async def run(self) -> None:
        """Dispatch messages until cancelled; on cancellation the handlers in flight are cancelled too."""
        if self._running:
            raise RuntimeError("EventBus.run() is already running")
        self._running = True
        try:
            while True:
                _, _, msg = await self._queue.get()
                task = asyncio.create_task(self._dispatch(msg), name=f"dispatch:{type(msg).__name__}")
                self._tasks.add(task)
                task.add_done_callback(self._on_task_done)
        finally:
            self._running = False
            for task in list(self._tasks):
                task.cancel()
            if self._tasks:
                await asyncio.gather(*self._tasks, return_exceptions=True)

    # A subscriber of Event or BusMessage also receives the subclasses, so the lookup walks the
    # MRO of the concrete type. A handler subscribed at several levels of one hierarchy is called
    # once (as an executor if any of its subscriptions makes it one). A tuple is returned, so a
    # subscribe during a dispatch cannot alter the dispatch in progress.
    def _routes_for(self, msg_type: type[BusMessage]) -> tuple[_Route, ...]:
        routes = self._routes.get(msg_type)
        if routes is None:
            executes: dict[Handler[Any], bool] = {}
            for cls in msg_type.__mro__:
                if issubclass(cls, BusMessage) and cls in self._subscribers:
                    is_executor = issubclass(cls, Command) and cls is not Command
                    for handler in self._subscribers[cls]:
                        executes[handler] = executes.get(handler, False) or is_executor
            routes = self._routes[msg_type] = tuple(_Route(h, e) for h, e in executes.items())
        return routes

    async def _dispatch(self, msg: BusMessage) -> None:
        try:
            routes = self._routes_for(type(msg))
            if isinstance(msg, Command) and not any(route.executes for route in routes):
                self._report(msg, "EventBus", UnroutedCommandError(f"no handler executes {type(msg).__name__}"), True)
            # each call reports its own failure, so gather never raises; it only waits for all
            await asyncio.gather(*(self._call(route, msg) for route in routes), return_exceptions=True)
        finally:
            # after any report: the ErrorMessage is already counted when join() is released
            self._queue.task_done()

    async def _call(self, route: _Route, msg: BusMessage) -> None:
        try:
            await route.handler(msg)
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise  # the bus is shutting down: a cancellation, not a failure
            self._report(msg, _name_of(route.handler), HandlerCancelledError("handler was cancelled"), route.executes)
        except Exception as exc:  # noqa: BLE001 - every handler failure becomes an ErrorMessage
            self._report(msg, _name_of(route.handler), exc, route.executes)

    # Components never need a try/except just to make a failure visible: the bus reports it.
    def _report(self, msg: BusMessage, source: str, exc: Exception, executes: bool) -> None:
        if isinstance(msg, ErrorMessage):
            # a failure while handling an ErrorMessage cannot travel on the bus: it would loop
            _log.error("%s failed while handling an ErrorMessage: %r", source, exc)
            return
        self.publish_nowait(
            ErrorMessage(
                source=source,
                error=exc,
                trigger=type(msg),
                # only the failed execution of a turn's order ends that turn
                request_id=msg.request_id if executes and isinstance(msg, TurnCommand) else None,
            )
        )

    def _on_task_done(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (exc := task.exception()) is not None:
            _log.error("unexpected error in %s: %r", task.get_name(), exc)  # a bug of the bus itself
