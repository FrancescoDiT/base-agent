import asyncio
import threading
from collections.abc import Callable
from typing import Any, Final

from base_agent.bus.bus_message import AskAgentCommand
from base_agent.bus.event_bus import EventBus
from base_agent.workers.active_worker import ActiveWorker

PROMPT: Final = "> "


def _set_result[T](future: asyncio.Future[T], value: T) -> None:
    if not future.done():
        future.set_result(value)


def _set_exception(future: asyncio.Future[Any], exc: BaseException) -> None:
    if not future.done():
        future.set_exception(exc)


# Proactive producer: it only reads lines and publishes one AskAgentCommand per line. The busy
# and error rules belong to the StateMachine, so a line typed while the agent is reasoning is
# still published and the machine rejects it.
class KeyboardInputWorker(ActiveWorker):
    def __init__(self, bus: EventBus, *, read_line: Callable[[str], str] = input) -> None:
        super().__init__(bus)
        self._read_line = read_line

    async def run(self) -> None:
        while True:
            try:
                line = await self._read()
            except EOFError:
                return  # stdin closed: Ctrl-D or end of a pipe
            query = line.strip()
            if query:
                await self._bus.publish(AskAgentCommand(query=query))

    # The blocking read runs in a daemon thread and not in asyncio.to_thread: asyncio.run()
    # joins its executor threads on shutdown, so Ctrl-C at the prompt would hang until Enter.
    # A daemon thread never keeps the process alive. If run() was cancelled while the thread
    # is still blocked, the line that arrives later is dropped by the done() guards.
    async def _read(self) -> str:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[str] = loop.create_future()

        def read() -> None:  # in the reader thread
            try:
                line = self._read_line(PROMPT)
            except Exception as exc:  # EOFError included: run() decides what it means
                loop.call_soon_threadsafe(_set_exception, future, exc)
            else:
                loop.call_soon_threadsafe(_set_result, future, line)

        threading.Thread(target=read, name="keyboard-input", daemon=True).start()
        return await future
