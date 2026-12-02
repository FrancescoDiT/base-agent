import asyncio
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from itertools import count
from typing import Any, TypeVar


@dataclass(frozen=True, slots=True)
class BusMessage:
    # Inherited by Events and Commands
    timestamp: float = field(default_factory=time.monotonic, kw_only=True)
    priority: int = field(default=10, kw_only=True)  # 0 = [PRIO], 10 = standard


@dataclass(frozen=True, slots=True)
class Event(BusMessage):
    pass


@dataclass(frozen=True, slots=True)
class Command(BusMessage):
    pass


@dataclass(frozen=True, slots=True)
class AskAgentCommand(Command):
    query: str


@dataclass(frozen=True, slots=True)
class CallModelCommand(Command):
    query: str


@dataclass(frozen=True, slots=True)
class QuerySubmitted(Event):
    query: str


@dataclass(frozen=True, slots=True)
class AnswerGenerated(Event):
    answer: str


M = TypeVar("M", bound=BusMessage)
Handler = Callable[[M], Awaitable[None]]


class EventBus:
    def __init__(self) -> None:
        # Allows higher-priority messages (lower integer) to be processed first
        self._queue: asyncio.PriorityQueue[tuple[int, int, BusMessage]] = asyncio.PriorityQueue()
        self._subscribers: dict[type[BusMessage], list[Handler[Any]]] = defaultdict(list)
        self._seq = count()
        self._tasks: set[asyncio.Task[None]] = set()

    def subscribe(self, msg_type: type[M], handler: Handler[M]) -> None:
        self._subscribers[msg_type].append(handler)

    def publish_nowait(self, msg: BusMessage) -> None:
        self._queue.put_nowait((msg.priority, next(self._seq), msg))

    async def publish(self, msg: BusMessage) -> None:
        await self._queue.put((msg.priority, next(self._seq), msg))

    async def join(self) -> None:
        await self._queue.join()

    async def _dispatch(self, msg: BusMessage) -> None:
        try:
            handlers = self._subscribers.get(type(msg), [])
            if handlers:
                results = await asyncio.gather(
                    *(handler(msg) for handler in handlers),
                    return_exceptions=True,
                )
                for result in results:
                    if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
                        print(f"[EVENT_BUS] Handler error for {type(msg).__name__}: {result!r}")
        finally:
            self._queue.task_done()

    def _on_task_done(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (exc := task.exception()) is not None:
            print(f"[EVENT_BUS] Unexpected error in dispatch task: {exc!r}")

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
