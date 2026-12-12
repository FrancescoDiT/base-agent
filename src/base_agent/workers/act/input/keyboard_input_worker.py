import asyncio
import contextlib
import threading
from collections.abc import Callable
from typing import Any, Final

from base_agent.agent.messages import AskAgentCommand
from base_agent.bus.outbox import Outbox
from base_agent.workers.active_worker import ActiveWorker

PROMPT: Final = "> "


def _deliver(loop: asyncio.AbstractEventLoop, callback: Callable[..., None], *args: Any) -> None:
    # The loop may have closed while the reader thread was blocked (Ctrl-C): nobody waits any more.
    with contextlib.suppress(RuntimeError):
        loop.call_soon_threadsafe(callback, *args)


def _set_result[T](future: asyncio.Future[T], value: T) -> None:
    if not future.done():  # done = run() was cancelled meanwhile: the late line is dropped
        future.set_result(value)


def _set_exception(future: asyncio.Future[Any], exc: BaseException) -> None:
    if not future.done():
        future.set_exception(exc)


class KeyboardInputWorker(ActiveWorker):
    """Reads lines and publishes one AskAgentCommand per non-blank line, until stdin is closed.

    It holds no agent state: a line typed while the agent is busy is published anyway, and the
    state machine rejects it."""

    def __init__(self, *, read_line: Callable[[str], str] = input, prompt: str = PROMPT) -> None:
        self._read_line = read_line
        self._prompt = prompt

    async def run(self, out: Outbox) -> None:
        while True:
            try:
                line = await self._read()
            except EOFError:
                return  # stdin closed: Ctrl-D or end of a pipe
            query = line.strip()
            if query:
                await out.publish(AskAgentCommand(query=query))

    # The blocking read runs in a daemon thread, not in asyncio.to_thread: asyncio.run() joins its
    # executor threads on shutdown, so Ctrl-C at the prompt would hang until Enter. A daemon thread
    # never keeps the process alive.
    async def _read(self) -> str:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[str] = loop.create_future()

        def read() -> None:  # in the reader thread
            try:
                line = self._read_line(self._prompt)
            except Exception as exc:  # noqa: BLE001 - handed to run(), which decides (EOFError ends it)
                _deliver(loop, _set_exception, future, exc)
            else:
                _deliver(loop, _set_result, future, line)

        threading.Thread(target=read, name="keyboard-input", daemon=True).start()
        return await future
