import asyncio

from openai import AsyncOpenAI

from base_agent.agent.agent import StateMachine
from base_agent.agent.conversation import new_conversation
from base_agent.bus.event_bus import EventBus
from base_agent.workers.act.input.keyboard_input_worker import KeyboardInputWorker
from base_agent.workers.react.llm.model_adapter import ModelWorker
from base_agent.workers.react.log.logger_worker import LoggerWorker


async def main() -> None:
    # OPENAI_API_KEY (and optionally OPENAI_BASE_URL) come from the environment. Built first, so a missing key stops the program before the prompt is shown.
    client = AsyncOpenAI()
    bus = EventBus()
    conversation = new_conversation()  # the single chat history of the process, shared by reference with every state
    machine = StateMachine(bus, conversation)
    ModelWorker(bus, client)
    LoggerWorker(bus)  # prints the whole trajectory: states, commands, events and errors
    keyboard = KeyboardInputWorker(bus)

    bus_task = asyncio.create_task(bus.run())
    input_task: asyncio.Task[None] | None = None
    try:
        await machine.start()
        input_task = asyncio.create_task(keyboard.run())
        await input_task
        # Lets the turn in flight finish after EOF. join() waits for the whole chain (a handler
        # publishes before its own message is marked done, so the queue is never empty half way
        # through a turn), and the producer has stopped: "bus idle" really means done.
        await asyncio.wait_for(bus.join(), timeout=30.0)
        print(f"[MAIN] Final agent state: {machine.state_name}")
    finally:
        tasks = [t for t in (input_task, bus_task) if t is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await client.close()


def cli() -> None:
    asyncio.run(main())


if __name__ == "__main__":
    cli()
