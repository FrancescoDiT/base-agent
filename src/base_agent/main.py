import asyncio

from base_agent.agent.agent import StateMachine
from base_agent.bus.bus_message import AskAgentCommand
from base_agent.bus.event_bus import EventBus
from base_agent.workers.react.llm.model_adapter import ModelWorker
from base_agent.workers.react.log.logger_worker import LoggerWorker


async def main() -> None:
    bus = EventBus()
    machine = StateMachine(bus)
    ModelWorker(bus)
    LoggerWorker(bus)  # prints the whole trajectory: states, commands, events and errors

    bus_task = asyncio.create_task(bus.run())
    try:
        await machine.start()
        await bus.publish(AskAgentCommand(query="Chi ha vinto i mondiali 2006?"))
        # join() waits for the whole chain: a handler publishes before its own message is
        # marked done, so the queue is never empty half way through a turn
        await asyncio.wait_for(bus.join(), timeout=30.0)
        print(f"[MAIN] Final agent state: {machine.state_name}")
    finally:
        bus_task.cancel()
        await asyncio.gather(bus_task, return_exceptions=True)


def cli() -> None:
    asyncio.run(main())


if __name__ == "__main__":
    cli()
