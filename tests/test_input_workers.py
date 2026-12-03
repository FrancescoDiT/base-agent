"""Behavioural tests for the active input workers and the interactive main."""

import asyncio
import unittest

from base_agent.bus.bus_message import AskAgentCommand, BusMessage
from base_agent.bus.event_bus import EventBus
from base_agent.workers.active_worker import ActiveWorker

TIMEOUT = 5.0


class InputTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.bus = EventBus()
        self.seen: list[BusMessage] = []
        self.bus.subscribe(BusMessage, self._record)
        self.bus_task = asyncio.create_task(self.bus.run())

    async def asyncTearDown(self) -> None:
        self.bus_task.cancel()
        await asyncio.gather(self.bus_task, return_exceptions=True)

    async def _record(self, msg: BusMessage) -> None:
        self.seen.append(msg)

    async def settle(self) -> None:
        await asyncio.wait_for(self.bus.join(), TIMEOUT)

    def queries(self) -> list[str]:
        return [m.query for m in self.seen if isinstance(m, AskAgentCommand)]


class ActiveWorkerContractTests(InputTestCase):
    async def test_subclass_without_run_cannot_be_instantiated(self) -> None:
        class NoRun(ActiveWorker):
            pass

        with self.assertRaises(TypeError):
            NoRun(self.bus)  # ty: ignore[abstract-class-instantiation]

    async def test_run_publishes_through_the_stored_bus(self) -> None:
        class Probe(ActiveWorker):
            async def run(self) -> None:
                await self._bus.publish(AskAgentCommand(query="from probe"))

        await asyncio.wait_for(Probe(self.bus).run(), TIMEOUT)
        await self.settle()
        self.assertEqual(self.queries(), ["from probe"])


if __name__ == "__main__":
    unittest.main()
