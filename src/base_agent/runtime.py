"""AgentRuntime: wires the workers to the bus and owns the lifecycle of one agent."""

import asyncio
import logging
from collections.abc import Iterable

from base_agent.agent.state_machine import StateMachine
from base_agent.bus.bus_message import BusMessage, ErrorMessage
from base_agent.bus.event_bus import EventBus
from base_agent.bus.outbox import Outbox
from base_agent.workers.active_worker import ActiveWorker
from base_agent.workers.reactive_worker import Reaction, ReactiveWorker

_log = logging.getLogger(__name__)


class _Subscription:
    """Adapts a reactive worker's reaction to a bus handler. It hands the reaction a fresh Outbox
    and closes it when the reaction returns. Equal for the same worker and reaction, so attaching
    a worker twice cannot duplicate deliveries (the bus deduplicates equal handlers)."""

    def __init__(self, bus: EventBus, reaction: Reaction, publishes: tuple[type[BusMessage], ...]) -> None:
        self._bus = bus
        self._reaction = reaction
        self._publishes = publishes
        self.__qualname__: str = getattr(reaction, "__qualname__", repr(reaction))  # the bus names failures after it

    async def __call__(self, msg: BusMessage) -> None:
        out = Outbox(self._bus, allowed=self._publishes, owner=self.__qualname__)
        try:
            await self._reaction(msg, out)
        finally:
            out.close()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Subscription) and other._reaction == self._reaction and other._bus is self._bus

    def __hash__(self) -> int:
        return hash(self._reaction)


def attach(bus: EventBus, worker: ReactiveWorker) -> None:
    """Subscribe every reaction of a reactive worker. Attaching the same worker twice is a no-op."""
    for topic, reaction in worker.reactions():
        bus.subscribe(topic, _Subscription(bus, reaction, worker.publishes))


class AgentRuntime:
    """Runs one agent: the bus, the state machine, its reactive and its active workers.

    run() starts the bus and the machine, runs every active worker until all of them have returned
    (or one has failed: its failure is reported as an ErrorMessage and the others are cancelled),
    then lets the work in flight finish for at most `shutdown_timeout` seconds."""

    def __init__(
        self,
        bus: EventBus,
        machine: StateMachine,
        *,
        reactive: Iterable[ReactiveWorker] = (),
        active: Iterable[ActiveWorker] = (),
        shutdown_timeout: float = 30.0,
    ) -> None:
        if shutdown_timeout <= 0:
            raise ValueError("shutdown_timeout must be positive")
        self._bus = bus
        self._machine = machine
        self._active = tuple(active)
        self._shutdown_timeout = shutdown_timeout
        for worker in reactive:
            attach(bus, worker)

    @property
    def machine(self) -> StateMachine:
        return self._machine

    async def run(self) -> bool:
        """Returns False when an active worker failed (the failure is already on the bus)."""
        bus_task = asyncio.create_task(self._bus.run(), name="event-bus")
        try:
            await self._machine.start()
            ok = await self._run_active_workers()
            await self._drain()
            return ok
        finally:
            bus_task.cancel()
            await asyncio.gather(bus_task, return_exceptions=True)

    async def _run_active_workers(self) -> bool:
        failed = False
        try:
            async with asyncio.TaskGroup() as group:
                for worker in self._active:
                    group.create_task(self._supervise(worker), name=f"active:{type(worker).__qualname__}")
        except* Exception:  # noqa: BLE001 - each failure was already reported by _supervise
            failed = True
        return not failed

    async def _supervise(self, worker: ActiveWorker) -> None:
        name = type(worker).__qualname__
        out = Outbox(self._bus, allowed=worker.publishes, owner=name)
        try:
            await worker.run(out)
        except Exception as exc:
            self._bus.publish_nowait(ErrorMessage(source=f"{name}.run", error=exc))
            raise  # the TaskGroup cancels the other active workers
        finally:
            out.close()

    async def _drain(self) -> None:
        try:
            async with asyncio.timeout(self._shutdown_timeout):
                await self._bus.join()
        except TimeoutError:
            _log.warning("shutdown: work still in flight after %ss was abandoned", self._shutdown_timeout)
